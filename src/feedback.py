"""Guarda as fotos que você confirmou ou corrigiu no app, para usar no próximo treino.

  fotos_reais/<pokemon certo>/real_<AAAAMMDD-HHMMSS>_<hash>.jpg    os mesmos bytes que a IA recebeu
  fotos_reais_outros/<pokemon>/real_...jpg                         Pokémon que a IA ainda não conhece (fora do treino)
  fotos_reais/registro.jsonl                                       palpite, confiança e resposta certa de cada foto

Na nuvem o disco some quando a máquina desliga. Com FOTOS_BUCKET=<nome>, as mesmas pastas e o mesmo registro ficam
em um bucket do Google Cloud Storage (nuvem/baixar_fotos.sh traz tudo para o PC).

Nada aqui muda a IA na hora: as fotos só ensinam quando entram em um treino novo.
"""
import hashlib
import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path

from common import ROOT

PHOTOS_DIR = Path(os.getenv("FOTOS_DIR", ROOT / "fotos_reais"))
EXTS = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp"}
MAX_CLOUD_PHOTOS = 5000  # a API da nuvem é pública: isto e o limite abaixo mantêm o bucket dentro dos 5 GB grátis
MAX_CLOUD_BYTES = 1_000_000  # o app manda ~50 KB por foto
SLUG = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")  # nome da PokeAPI; também impede "../" no nome da pasta


def make_store():
    bucket = os.getenv("FOTOS_BUCKET")
    return CloudFeedbackStore(bucket) if bucket else FeedbackStore()


def check(fmt, correct, known):
    if fmt not in EXTS:
        raise ValueError("Formato de imagem não aceito (use JPEG ou PNG).")
    if not known and (len(correct) > 60 or not SLUG.fullmatch(correct)):
        raise ValueError("Nome de Pokémon inválido (use o nome da PokeAPI, ex.: mr-mime).")


def make_entry(now, digest, file, correct, predicted, confidence, known):
    return {
        "data": now.isoformat(timespec="seconds"),
        "foto": digest,
        "arquivo": file,
        "palpite": predicted,
        "confianca": round(confidence, 4),
        "certo": correct,
        "acertou": predicted == correct,
        "conhecido": known,
    }


def read_log(text):
    """Última resposta de cada foto: {foto: linha do registro}."""
    last = {}
    for line in text.splitlines():
        try:
            e = json.loads(line)
            last[e["foto"]] = {"arquivo": e["arquivo"], "conhecido": e["conhecido"], "acertou": e["acertou"]}
        except (ValueError, KeyError, TypeError):
            continue  # linha cortada (ex.: o PC desligou no meio): ignora
    return last


def score(last):
    """Placar por foto: se a resposta foi trocada, vale a última. Pokémon que a IA não conhece não conta."""
    hits = [bool(e["acertou"]) for e in last.values() if e["conhecido"]]
    return {"acertos": sum(hits), "total": len(hits)}


class FeedbackStore:
    """Guarda em pastas do PC."""

    def __init__(self, folder=PHOTOS_DIR):
        self.dir = Path(folder)
        # separada: uma pasta nova dentro de fotos_reais viraria uma classe nova, com 1 foto, no treino
        self.others = self.dir.with_name(self.dir.name + "_outros")
        self.log = self.dir / "registro.jsonl"
        self._lock = threading.Lock()  # duas respostas ao mesmo tempo não podem embaralhar o registro

    def save(self, raw, fmt, correct, predicted, confidence, known=True):
        """raw: bytes da imagem. known: a IA conhece o Pokémon certo?
        Responder de novo sobre a mesma foto troca a resposta anterior."""
        check(fmt, correct, known)
        digest = hashlib.sha256(raw).hexdigest()[:12]
        now = datetime.now()
        with self._lock:
            old = [p for d in (self.dir, self.others) for p in d.glob(f"*/real_*_{digest}.*")]
            # mantém o nome (e a data) da primeira vez
            name = old[0].name if old else f"real_{now:%Y%m%d-%H%M%S}_{digest}{EXTS[fmt]}"
            dest = (self.dir if known else self.others) / correct / name
            self.dir.mkdir(parents=True, exist_ok=True)  # o registro fica sempre aqui
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{name}.tmp")
            tmp.write_bytes(raw)
            tmp.replace(dest)  # nunca deixa uma foto pela metade na pasta do treino
            for p in old:
                if p != dest:
                    p.unlink()
            entry = make_entry(now, digest, dest.relative_to(self.dir.parent).as_posix(), correct, predicted, confidence, known)
            with self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return entry, score(read_log(self.log.read_text("utf-8")))


class CloudFeedbackStore:
    """Guarda em um bucket do Google Cloud Storage, com os mesmos nomes de pasta e arquivo."""

    LOG = "fotos_reais/registro.jsonl"

    def __init__(self, bucket_name):
        self.bucket_name = bucket_name
        self._bucket = None  # conecta na primeira foto, para não atrasar a partida da API
        self._lock = threading.Lock()

    def save(self, raw, fmt, correct, predicted, confidence, known=True):
        check(fmt, correct, known)
        if len(raw) > MAX_CLOUD_BYTES:
            raise ValueError("Imagem grande demais (reduza antes de enviar).")
        from google.api_core.exceptions import GoogleAPIError, NotFound, PreconditionFailed
        from google.auth.exceptions import GoogleAuthError

        digest = hashlib.sha256(raw).hexdigest()[:12]
        now = datetime.now()
        try:
            with self._lock:
                if self._bucket is None:
                    from google.cloud import storage
                    self._bucket = storage.Client().bucket(self.bucket_name)
                for _ in range(5):
                    log = self._bucket.blob(self.LOG)
                    try:
                        text = log.download_as_bytes().decode("utf-8")
                        version = log.generation
                    except NotFound:
                        text, version = "", 0
                    last = read_log(text)
                    old = last.get(digest, {}).get("arquivo")
                    if not old and len(last) >= MAX_CLOUD_PHOTOS:
                        raise OSError("o espaço das fotos na nuvem está cheio")
                    name = old.rsplit("/", 1)[-1] if old else f"real_{now:%Y%m%d-%H%M%S}_{digest}{EXTS[fmt]}"
                    file = f"{'fotos_reais' if known else 'fotos_reais_outros'}/{correct}/{name}"
                    self._bucket.blob(file).upload_from_string(raw, content_type=f"image/{'png' if fmt == 'PNG' else 'webp' if fmt == 'WEBP' else 'jpeg'}")
                    entry = make_entry(now, digest, file, correct, predicted, confidence, known)
                    text += json.dumps(entry, ensure_ascii=False) + "\n"
                    try:
                        # só grava se ninguém mexeu no registro desde a leitura (ex.: durante uma atualização da API)
                        self._bucket.blob(self.LOG).upload_from_string(text, content_type="application/x-ndjson", if_generation_match=version)
                    except PreconditionFailed:
                        continue
                    if old and old != file:
                        try:
                            self._bucket.blob(old).delete()
                        except NotFound:
                            pass  # já tinha sido apagada à mão
                    return entry, score(read_log(text))
                raise OSError("muita gente respondendo ao mesmo tempo, tente de novo")
        except (GoogleAPIError, GoogleAuthError) as e:
            raise OSError(f"o Google Cloud Storage recusou ({type(e).__name__})")
