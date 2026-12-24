"""Gerador de imagens 3D: abre uma página que fotografa os modelos 3D de vários ângulos
e salva os PNGs direto em dataset3d/<pokemon>/ (só usa a biblioteca padrão do Python).

  python src/gerador3d.py                 # http://localhost:8033
  python src/gerador3d.py --out outra_pasta --port 9000

Depois:  python src/train_light.py --data dataset datasettemp dataset3d
"""
import argparse
import json
import re
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from common import RENDER_PREFIX, ROOT

PAGE_DIR = ROOT / "gerador3d"
MAX_BYTES = 20 * 1024 * 1024
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SAVE_PATH = re.compile(rf"/api/imagens/([a-z0-9]+(?:-[a-z0-9]+)*)/({RENDER_PREFIX}\d{{4}}\.png)")


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".wasm": "application/wasm"}

    def __init__(self, *args, out_dir, **kw):
        self.out_dir = out_dir
        super().__init__(*args, directory=str(PAGE_DIR), **kw)

    def log_message(self, *args):
        pass  # centenas de imagens por minuto: não polui o terminal

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def reply(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Só aceita pedidos feitos a localhost (impede que outro site use este servidor)."""
        return urlsplit(f"//{self.headers.get('Host', '')}").hostname in ("localhost", "127.0.0.1")

    def do_GET(self):
        if urlsplit(self.path).path != "/api/imagens":
            return super().do_GET()
        if not self.local():
            return self.reply(403, {"erro": "acesso só por localhost"})
        counts = {}
        if self.out_dir.is_dir():
            for d in self.out_dir.iterdir():
                if d.is_dir():
                    counts[d.name] = sum(1 for _ in d.glob(f"{RENDER_PREFIX}*.png"))
        self.reply(200, {"pasta": str(self.out_dir), "imagens": counts})

    def do_PUT(self):
        # PUT vindo de outro site exige autorização prévia (CORS), que este servidor nunca dá.
        m = SAVE_PATH.fullmatch(self.path)
        size = int(self.headers.get("Content-Length") or 0)
        if not self.local() or not m or not 0 < size <= MAX_BYTES:
            self.close_connection = True
            return self.reply(400, {"erro": "pedido inválido"})
        body = self.rfile.read(size)
        if not body.startswith(PNG_MAGIC):
            return self.reply(400, {"erro": "o arquivo não é PNG"})
        folder = self.out_dir / m[1]
        try:
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / (m[2] + ".tmp")
            tmp.write_bytes(body)
            tmp.replace(folder / m[2])  # nunca deixa um PNG pela metade
        except OSError as e:
            return self.reply(500, {"erro": f"não consegui salvar: {e.strerror}"})
        self.reply(201, {"ok": True})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "dataset3d", help="onde salvar (padrão: dataset3d/)")
    ap.add_argument("--port", type=int, default=8033)
    ap.add_argument("--no-browser", action="store_true", help="não abre o navegador sozinho")
    a = ap.parse_args()
    out = a.out.resolve()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), partial(Handler, out_dir=out))
    url = f"http://localhost:{a.port}"
    print(f"Gerador 3D em {url}\nImagens salvas em {out}\nCtrl+C para sair.")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
