// Para onde vão as imagens: pasta do projeto (servidor local) ou um .zip baixado no navegador.
import { Zip, ZipPassThrough } from './vendor/libs/fflate.module.js';

/** Imagens que já existem na pasta do projeto, ou null se a página não veio do servidor local. */
export async function folderStatus() {
  const res = await fetch('api/imagens').catch(() => null);
  return res?.ok ? res.json().catch(() => null) : null;
}

export class FolderOutput {
  async save(name, file, blob) {
    const res = await fetch(`api/imagens/${name}/${file}`, { method: 'PUT', body: blob }).catch(() => null);
    if (res?.ok) return;
    const why = res ? (await res.json().catch(() => ({}))).erro : 'o servidor parou (rode gerador3d.py de novo)';
    throw Object.assign(new Error(why ?? 'não consegui salvar'), { fatal: true });
  }
  async finish() {}
}

export class ZipOutput {
  constructor() {
    this.parts = [];
    this.zip = new Zip((err, chunk) => {
      if (err) throw err;
      this.parts.push(new Blob([chunk])); // Blob deixa o navegador guardar em disco
    });
  }
  async save(name, file, blob) {
    // PNG já é comprimido: só empacota
    const entry = new ZipPassThrough(`dataset3d/${name}/${file}`);
    this.zip.add(entry);
    entry.push(new Uint8Array(await blob.arrayBuffer()), true);
  }
  async finish(total) {
    this.zip.end();
    if (!total) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(this.parts, { type: 'application/zip' }));
    a.download = 'dataset3d.zip';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }
}
