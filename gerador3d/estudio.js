// Estúdio: carrega um modelo 3D e tira "fotos" dele com fundo transparente.
import * as THREE from 'three';
import { GLTFLoader } from './vendor/loaders/GLTFLoader.js';
import { DRACOLoader } from './vendor/loaders/DRACOLoader.js';
import { FLAMES } from './ajustes.js';
import { RoomEnvironment } from './vendor/environments/RoomEnvironment.js';

// Mesma fonte do PokeApp (MODEL_3D_BASE em src/config.ts).
const MODEL_BASE = 'https://raw.githubusercontent.com/Pokemon-3D-api/assets/main/models/opt/regular';
const MAX_POINTS = 4000; // vértices usados para enquadrar
const RAD = Math.PI / 180;

/** Sorteio com semente: o mesmo Pokémon com as mesmas opções gera sempre as mesmas imagens. */
function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Troca o cinza de uma textura de chama por laranja (escuro) até amarelo (claro). */
function paintFlame(map) {
  const { width, height } = map.image;
  const canvas = Object.assign(document.createElement('canvas'), { width, height });
  const ctx = canvas.getContext('2d');
  ctx.drawImage(map.image, 0, 0);
  const img = ctx.getImageData(0, 0, width, height);
  for (let i = 0; i < img.data.length; i += 4) {
    const k = img.data[i] / 255;
    img.data.set([245, 90 + 125 * k, 25 + 35 * k, 255], i);
  }
  ctx.putImageData(img, 0, 0);
  map.source.data?.close?.();
  map.source = new THREE.Source(canvas);
  map.needsUpdate = true;
}

/** Lista de fotos: o giro é dividido em fatias iguais, com um pequeno sorteio dentro de cada uma. */
export function planShots(id, { count, turn, low, high, light }) {
  const rnd = random(id * 7919);
  const between = (a, b) => a + (b - a) * rnd();
  return Array.from({ length: count }, (_, i) => ({
    azimuth: -turn + ((i + rnd()) / count) * 2 * turn,
    // a proporção áurea espalha as alturas sem repetir o mesmo par giro/altura
    elevation: low + ((i * 0.618034 + rnd() * 0.15) % 1) * (high - low),
    roll: between(-8, 8),
    fill: between(0.78, 0.96),
    pose: rnd(),
    exposure: light ? between(0.75, 1.3) : 1,
    lightAngle: light ? between(-80, 80) : 30,
    lightPower: light ? between(0.6, 2.6) : 1.5,
    warmth: light ? between(-1, 1) : 0,
  }));
}

export class Studio {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setClearColor(0, 0);
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
    this.key = new THREE.DirectionalLight(0xffffff, 1.5);
    this.scene.add(this.key);
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();
    this.loader = new GLTFLoader().setDRACOLoader(new DRACOLoader().setDecoderPath('./vendor/draco/'));
    this.probe = document.createElement('canvas');
    this.probe.width = this.probe.height = 32;
  }

  async load(id) {
    let res;
    for (let attempt = 1; ; attempt++) {
      res = await fetch(`${MODEL_BASE}/${id}.glb`).catch(() => null);
      if (res?.ok) break;
      if (res?.status === 404) throw new Error('não tem modelo 3D');
      if (attempt === 3) throw new Error('não consegui baixar o modelo');
      await new Promise((r) => setTimeout(r, attempt * 1500));
    }
    const gltf = await this.loader.parseAsync(await res.arrayBuffer(), '');
    const model = gltf.scene;
    const meshes = [];
    const flames = new Set();
    model.traverse((o) => {
      if (o.isLight) o.visible = false; // a luz é sempre a do estúdio
      if (!o.isMesh) return;
      o.frustumCulled = false;
      meshes.push(o);
      for (const mat of [o.material].flat()) if (FLAMES[id]?.includes(mat.name) && mat.map) flames.add(mat.map);
    });
    flames.forEach(paintFlame);
    const total = meshes.reduce((n, m) => n + m.geometry.attributes.position.count, 0);
    const step = Math.max(1, Math.floor(total / MAX_POINTS));
    const clip = gltf.animations[0];
    const mixer = clip && new THREE.AnimationMixer(model);
    if (mixer) mixer.clipAction(clip).play();
    return { model, meshes, step, clip, mixer };
  }

  /** Coloca o modelo na cena (tira o anterior e libera a memória da placa de vídeo). */
  show(item) {
    if (this.item === item) return;
    this.clear();
    this.item = item;
    this.scene.add(item.model);
  }

  clear() {
    if (!this.item) return;
    this.scene.remove(this.item.model);
    this.item.mixer?.stopAllAction();
    for (const mesh of this.item.meshes) {
      mesh.geometry.dispose();
      mesh.skeleton?.dispose();
      for (const mat of [mesh.material].flat()) {
        for (const v of Object.values(mat)) {
          if (v?.isTexture) {
            v.dispose();
            v.source.data?.close?.();
          }
        }
        mat.dispose();
      }
    }
    this.item = null;
  }

  /** Pontos do modelo na pose atual (com esqueleto), para enquadrar pelo que aparece de verdade. */
  points() {
    const { model, meshes, step } = this.item;
    model.updateMatrixWorld(true);
    const out = [];
    for (const mesh of meshes) {
      mesh.skeleton?.update();
      const n = mesh.geometry.attributes.position.count;
      for (let i = 0; i < n; i += step) {
        const p = mesh.getVertexPosition(i, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld);
        if (Number.isFinite(p.x + p.y + p.z)) out.push(p);
      }
    }
    if (!out.length) throw new Error('o modelo está vazio');
    return out;
  }

  frame(points, shot) {
    const az = shot.azimuth * RAD, el = shot.elevation * RAD;
    const back = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
    const target = new THREE.Box3().setFromPoints(points).getCenter(new THREE.Vector3());
    const cam = this.camera;
    cam.position.copy(target).add(back);
    cam.up.set(0, 1, 0);
    cam.lookAt(target);
    cam.rotateZ(shot.roll * RAD);
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(cam.quaternion);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(cam.quaternion);
    const local = points.map((p) => {
      const d = p.clone().sub(target);
      return [d.dot(right), d.dot(up), d.dot(back)];
    });
    const tan = Math.tan((cam.fov / 2) * RAD);
    const half = tan * shot.fill;
    const front = local.reduce((m, p) => Math.max(m, p[2]), -Infinity);
    let cx = 0, cy = 0, dist = 0;
    for (let k = 0; k < 4; k++) {
      // menor distância em que todos os pontos cabem no quadro
      dist = front;
      for (const [x, y, z] of local) dist = Math.max(dist, z + Math.max(Math.abs(x - cx), Math.abs(y - cy)) / half);
      dist = Math.max(dist, front + 1e-4);
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const [x, y, z] of local) {
        const s = dist - z, u = (x - cx) / s, v = (y - cy) / s;
        x0 = Math.min(x0, u); x1 = Math.max(x1, u);
        y0 = Math.min(y0, v); y1 = Math.max(y1, v);
      }
      if (k < 3) {
        cx += ((x0 + x1) / 2) * dist;
        cy += ((y0 + y1) / 2) * dist;
      }
    }
    const depth = local.reduce((m, p) => Math.min(m, p[2]), Infinity);
    cam.position.copy(target).addScaledVector(right, cx).addScaledVector(up, cy).addScaledVector(back, dist);
    cam.near = Math.max((dist - front) * 0.5, dist * 1e-3);
    cam.far = (dist - depth) * 1.5;
    cam.updateProjectionMatrix();

    const la = (shot.azimuth + shot.lightAngle) * RAD;
    this.key.position.copy(target).add(new THREE.Vector3(Math.sin(la), 1, Math.cos(la)));
    this.key.target.position.copy(target);
    this.key.target.updateMatrixWorld();
    this.key.intensity = shot.lightPower;
    this.key.color.setRGB(1 + 0.12 * shot.warmth, 1, 1 - 0.12 * shot.warmth);
  }

  /** Desenha uma foto no canvas. */
  draw(shot, size) {
    this.renderer.setSize(size, size, false);
    const { mixer, clip } = this.item;
    if (mixer) mixer.setTime(shot.pose * clip.duration);
    this.frame(this.points(), shot);
    this.renderer.toneMappingExposure = shot.exposure;
    this.renderer.render(this.scene, this.camera);
  }

  /** Parte do quadro coberta pelo Pokémon (0..1). */
  coverage() {
    const ctx = this.probe.getContext('2d', { willReadFrequently: true });
    ctx.clearRect(0, 0, 32, 32);
    ctx.drawImage(this.canvas, 0, 0, 32, 32);
    const { data } = ctx.getImageData(0, 0, 32, 32);
    let n = 0;
    for (let i = 3; i < data.length; i += 4) n += data[i] > 40;
    return n / 1024;
  }

  async photo(shot, size) {
    this.draw(shot, size);
    if (this.coverage() < 0.02) throw new Error('a imagem saiu vazia');
    const blob = await new Promise((r) => this.canvas.toBlob(r, 'image/png'));
    if (!blob) throw new Error('o navegador não conseguiu criar o PNG');
    return blob;
  }
}
