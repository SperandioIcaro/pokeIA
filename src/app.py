"""API de reconhecimento (FastAPI + TFLite).

  pip install -r requirements-infer.txt
  uvicorn app:app --host 0.0.0.0 --port 8000      (rodando de dentro de src/)

POST /predict  {"image": "<base64 ou data:image/...;base64,...>", "find": true}
               com "find", a IA primeiro acha o Pokémon na imagem e só analisa aquele pedaço (ver finder.py)
GET  /labels   nomes que a IA conhece
POST /feedback {"image": "<a mesma imagem>", "correct": "pikachu", "predicted": "raichu", "confidence": 0.8}
               guarda a foto em fotos_reais/pikachu/ para o próximo treino (ver feedback.py)
"""
import base64
import os
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from classifier import Classifier, flatten
from feedback import make_store
from finder import Finder, square
from limite import Limiter, client_ip

MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.5"))
MAX_B64_CHARS = 8_000_000  # ~6 MB de imagem
CENTER = 0.8  # tamanho da mira do app em relação à largura da imagem (FRAME em src/vision/framing.ts)
state = {}
limiter = Limiter()


@asynccontextmanager
async def lifespan(_app):
    state["clf"] = Classifier()  # carrega uma vez só
    state["finder"] = Finder()
    state["feedback"] = make_store()
    yield


app = FastAPI(title="API de Predição de Pokémon", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class ImageData(BaseModel):
    image: str


class PredictData(ImageData):
    find: bool = False


class FeedbackData(ImageData):
    correct: str  # o Pokémon certo, segundo quem usou o app
    predicted: str  # o 1º palpite da IA
    confidence: float = Field(ge=0, le=1)


def decode_base64(b64: str) -> bytes:
    if len(b64) > MAX_B64_CHARS:
        raise ValueError("Imagem grande demais (reduza antes de enviar).")
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[-1]
    try:
        return base64.b64decode(b64)
    except ValueError:  # inclui binascii.Error e texto com acento
        raise ValueError("Imagem inválida: o base64 está corrompido.")


def open_image(raw: bytes) -> Image.Image:
    try:
        img = Image.open(BytesIO(raw))
        img.load()  # lê tudo agora: imagem cortada no meio só dá erro aqui
        return img
    except Image.DecompressionBombError:
        raise ValueError("Imagem grande demais (reduza antes de enviar).")
    except Exception:  # cada formato dá um erro diferente quando o arquivo está quebrado
        raise ValueError("Imagem inválida ou incompleta (use JPEG ou PNG).")


@app.get("/health")
def health():
    return {"ok": True, "classes": len(state["clf"].labels)}


def limit(request: Request):
    if not limiter.allow(client_ip(request)):
        raise HTTPException(status_code=429, detail="Muitos pedidos seguidos. Espere um minuto e tente de novo.")


@app.post("/predict", dependencies=[Depends(limit)])
def predict(data: PredictData):  # def (não async): roda em thread, não trava o servidor
    try:
        img = open_image(decode_base64(data.image))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    answer = {}
    if data.find:
        img = flatten(img)
        found = state["finder"].find(img)
        # não achou: analisa o meio da imagem, onde fica a mira do app
        crop = found["crop"] if found else square(img.width / 2, img.height / 2, min(img.size) * CENTER, img.size)
        answer["found"] = {**found, "crop": normalized(crop, img.size)} if found else None
        img = img.crop(crop)
    top = state["clf"].predict(img, top_k=3)
    best, conf = top[0]
    return {
        "status": "sucesso" if conf >= MIN_CONFIDENCE else "incerto",
        "pokemon": best if conf >= MIN_CONFIDENCE else None,
        "confidence": round(conf, 4),
        "top": [{"pokemon": n, "confidence": round(c, 4)} for n, c in top],
        **answer,
    }


def normalized(crop, size):
    """Recorte em pixels -> 0 a 1, que vale também para a foto original, maior, que ficou no celular."""
    x0, y0, x1, y1 = crop
    w, h = size
    return {"x": round(x0 / w, 4), "y": round(y0 / h, 4), "w": round((x1 - x0) / w, 4), "h": round((y1 - y0) / h, 4)}


@app.get("/labels")
def labels():
    return {"labels": state["clf"].labels}


@app.post("/feedback", dependencies=[Depends(limit)])
def feedback(data: FeedbackData):
    labels = state["clf"].labels
    if data.predicted not in labels:
        raise HTTPException(status_code=400, detail=f'A IA não conhece "{data.predicted}", então esse palpite não é dela.')
    known = data.correct in labels  # se não conhece, a foto fica guardada à parte
    try:
        raw = decode_base64(data.image)
        fmt = open_image(raw).format
        entry, score = state["feedback"].save(raw, fmt, data.correct, data.predicted, data.confidence, known)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Não consegui guardar a foto: {e.strerror or e}")
    return {"file": entry["arquivo"], "known": known, "hit": entry["acertou"], "hits": score["acertos"], "total": score["total"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
