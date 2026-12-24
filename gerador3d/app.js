import { Studio, planShots } from './estudio.js';
import { BAD } from './ajustes.js';
import { FolderOutput, ZipOutput, folderStatus } from './destinos.js';

const $ = (id) => document.getElementById(id);
const SPRITE = 'https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon';
const AHEAD = 3; // modelos baixados adiantado enquanto o atual é fotografado

// pokemon.json: [número, nome na PokeAPI, geração, tem modelo 3D]
const rows = await (await fetch('pokemon.json')).json();
const all = rows.map(([id, name, gen, has]) => ({ id, name, gen, has: !!has }));
const generations = [...new Set(all.map((p) => p.gen))];
const activeGens = new Set([1]);
const usable = (p) => p.has && !BAD[p.id];
const picked = new Set(all.filter((p) => p.gen === 1 && usable(p)).map((p) => p.id));
let done = {}; // nome -> imagens já salvas na pasta
let running = false;
let stopping = false;
let studio = null;

const pretty = (name) => name.replace(/(^|-)(\w)/g, (_, sep, c) => (sep ? ' ' : '') + c.toUpperCase());

function visible() {
  const q = $('search').value.trim().toLowerCase();
  return all.filter((p) => p.has && activeGens.has(p.gen) && (!q || p.name.includes(q) || pretty(p.name).toLowerCase().includes(q) || String(p.id) === q));
}

const selected = () => all.filter((p) => picked.has(p.id) && activeGens.has(p.gen));

function readOptions() {
  const num = (id) => {
    const el = $(id);
    const v = Math.round(Number(el.value));
    const ok = el.value !== '' && Number.isFinite(v);
    el.value = Math.min(+el.max, Math.max(+el.min, ok ? v : +el.defaultValue));
    return +el.value;
  };
  const a = num('low'), b = num('high');
  return {
    count: num('count'), size: +$('size').value, turn: +$('turn').value,
    low: Math.min(a, b), high: Math.max(a, b), light: $('light').checked,
  };
}

function renderSummary() {
  const n = selected().length;
  const missing = all.filter((p) => activeGens.has(p.gen) && !p.has).length;
  const images = n * (Number($('count').value) || 0);
  $('summary').textContent = `${n} Pokémon marcados, até ${images.toLocaleString('pt-BR')} imagens.`
    + (missing ? ` ${missing} desta seleção não têm modelo 3D.` : '');
  $('start').disabled = !running && !n;
}

function renderGrid() {
  $('grid').replaceChildren(...visible().map((p) => {
    const card = document.createElement('div');
    card.className = 'card';
    const label = document.createElement('label');
    const img = Object.assign(new Image(), { loading: 'lazy', alt: '', width: 80, height: 80, src: `${SPRITE}/${p.id}.png` });
    const box = Object.assign(document.createElement('input'), { type: 'checkbox', checked: picked.has(p.id) });
    box.onchange = () => {
      box.checked ? picked.add(p.id) : picked.delete(p.id);
      renderSummary();
    };
    const info = document.createElement('small');
    info.dataset.name = p.name;
    info.textContent = cardInfo(p);
    label.append(img, box, ` ${pretty(p.name)}`, info);
    const see = Object.assign(document.createElement('button'), { type: 'button', textContent: 'ver' });
    see.setAttribute('aria-label', `Ver ${pretty(p.name)}`);
    see.onclick = () => preview(p);
    card.append(label, see);
    return card;
  }));
  renderSummary();
}

const cardInfo = (p) => `nº ${p.id}${BAD[p.id] ? ` · ${BAD[p.id]}` : ''}${done[p.name] ? ` · ${done[p.name]} salvas` : ''}`;

function getStudio() {
  try {
    return (studio ??= new Studio($('view')));
  } catch {
    throw Object.assign(new Error('este navegador está sem WebGL (aceleração gráfica)'), { fatal: true });
  }
}

let previewRun = 0;
async function preview(p) {
  if (running) return;
  const run = ++previewRun;
  $('caption').textContent = `Carregando ${pretty(p.name)}…`;
  try {
    const st = getStudio();
    const item = await st.load(p.id);
    if (run !== previewRun || running) return;
    st.show(item);
    const opt = readOptions();
    const shots = planShots(p.id, opt);
    for (let i = 0; run === previewRun && !running; i = (i + 1) % shots.length) {
      st.draw(shots[i], opt.size);
      $('caption').textContent = `${pretty(p.name)}: imagem ${i + 1} de ${shots.length}`;
      await new Promise((r) => setTimeout(r, 450));
    }
  } catch (e) {
    if (run === previewRun) $('caption').textContent = `${pretty(p.name)}: ${e.message}`;
  }
}

function setRunning(on) {
  running = on;
  $('start').hidden = on;
  $('stop').hidden = !on;
  $('stop').disabled = false;
  $('bar').hidden = !on;
  for (const el of $('options').elements) el.disabled = on;
  if (!on) $('destFolder').disabled = !folderAvailable;
}

async function generate() {
  const opt = readOptions();
  const toFolder = $('destFolder').checked;
  const list = selected();
  const queue = toFolder && $('skip').checked ? list.filter((p) => (done[p.name] ?? 0) < opt.count) : list;
  $('errors').replaceChildren();
  if (!queue.length) {
    $('status').textContent = 'Nada a fazer: todos os marcados já estão prontos.';
    return;
  }
  previewRun++;
  stopping = false;
  setRunning(true);
  const output = toFolder ? new FolderOutput() : new ZipOutput();
  const total = queue.length * opt.count;
  const started = performance.now();
  let saved = 0, finished = 0, failed = 0, fatal = null;
  const fail = (p, e) => {
    failed++;
    const li = document.createElement('li');
    li.textContent = `${pretty(p.name)}: ${e.message}`;
    $('errors').append(li);
  };
  try {
    const st = getStudio();
    const loads = new Map();
    const want = (i) => {
      if (i < queue.length && !loads.has(i)) {
        const job = st.load(queue[i].id);
        job.catch(() => {}); // o erro é tratado quando chega a vez dele
        loads.set(i, job);
      }
    };
    for (let i = 0; i < queue.length && !stopping; i++) {
      const p = queue[i];
      for (let k = 0; k <= AHEAD; k++) want(i + k);
      $('caption').textContent = `${pretty(p.name)} (${i + 1} de ${queue.length})`;
      let mine = 0;
      try {
        st.show(await loads.get(i));
        for (const [n, shot] of planShots(p.id, opt).entries()) {
          if (stopping) break;
          const blob = await st.photo(shot, opt.size);
          await output.save(p.name, `3d_${String(n + 1).padStart(4, '0')}.png`, blob);
          saved++;
          mine++;
          const processed = i * opt.count + n + 1;
          $('bar').value = processed / total;
          const left = Math.ceil(((performance.now() - started) / processed) * (total - processed) / 60000);
          $('status').textContent = `${saved.toLocaleString('pt-BR')} imagens salvas. Faltam uns ${left} min.`;
        }
        if (!stopping) finished++;
      } catch (e) {
        if (e.fatal) throw e;
        fail(p, e);
      } finally {
        loads.delete(i);
        if (toFolder && mine) {
          done[p.name] = Math.max(done[p.name] ?? 0, mine);
          const info = document.querySelector(`small[data-name="${p.name}"]`);
          if (info) info.textContent = cardInfo(p);
        }
      }
    }
  } catch (e) {
    fatal = e;
  }
  try {
    await output.finish(saved);
  } catch (e) {
    fatal ??= e;
  }
  setRunning(false);
  const where = toFolder ? 'na pasta do projeto' : 'no arquivo dataset3d.zip';
  $('status').textContent = (fatal ? `Parou com erro: ${fatal.message}. ` : stopping ? 'Parado. ' : 'Pronto. ')
    + `${saved.toLocaleString('pt-BR')} imagens de ${finished} Pokémon ${where}.`
    + (failed ? ` ${failed} ${failed === 1 ? 'falhou' : 'falharam'}:` : '');
}

for (const g of generations) {
  const b = Object.assign(document.createElement('button'), { type: 'button', textContent: `${g}ª geração` });
  b.setAttribute('aria-pressed', activeGens.has(g));
  b.onclick = () => {
    if (running) return;
    const on = !activeGens.has(g);
    on ? activeGens.add(g) : activeGens.delete(g);
    for (const p of all) if (p.gen === g && usable(p)) on ? picked.add(p.id) : picked.delete(p.id);
    b.setAttribute('aria-pressed', on);
    renderGrid();
  };
  $('gens').append(b);
}
$('search').oninput = renderGrid;
$('count').oninput = renderSummary;
$('all').onclick = () => { visible().filter(usable).forEach((p) => picked.add(p.id)); renderGrid(); };
$('none').onclick = () => { visible().forEach((p) => picked.delete(p.id)); renderGrid(); };
$('options').onsubmit = (e) => e.preventDefault();
$('start').onclick = generate;
$('stop').onclick = () => { stopping = true; $('stop').disabled = true; };
window.onbeforeunload = (e) => { if (running) e.preventDefault(); };

const status = await folderStatus();
const folderAvailable = !!status;
if (status) {
  done = status.imagens;
  $('folderName').textContent = `Pasta ${status.pasta}`;
}
$('destFolder').disabled = !folderAvailable;
$(folderAvailable ? 'destFolder' : 'destZip').checked = true;
renderGrid();
