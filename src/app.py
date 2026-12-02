"""API de reconhecimento (FastAPI + TFLite).

  pip install -r requirements-infer.txt
  uvicorn app:app --host 0.0.0.0 --port 8000      (rodando de dentro de src/)

POST /predict  {"image": "<base64 ou data:image/...;base64,...>"}
"""
import base64
import binascii
import os
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from classifier import Classifier

MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.5"))
MAX_B64_CHARS = 8_000_000  # ~6 MB de imagem
state = {}


@asynccontextmanager
async def lifespan(_app):
    state["clf"] = Classifier()  # carrega uma vez só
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


def decode_image(b64: str) -> Image.Image:
    if len(b64) > MAX_B64_CHARS:
        raise ValueError("Imagem grande demais (reduza antes de enviar).")
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[-1]
    try:
        return Image.open(BytesIO(base64.b64decode(b64)))
    except (binascii.Error, OSError) as e:
        raise ValueError(f"Imagem inválida: {e}")


@app.get("/health")
def health():
    return {"ok": True, "classes": len(state["clf"].labels)}


@app.post("/predict")
def predict(data: ImageData):  # def (não async): roda em thread, não trava o servidor
    try:
        img = decode_image(data.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    top = state["clf"].predict(img, top_k=3)
    best, conf = top[0]
    return {
        "status": "sucesso" if conf >= MIN_CONFIDENCE else "incerto",
        "pokemon": best if conf >= MIN_CONFIDENCE else None,
        "confidence": round(conf, 4),
        "top": [{"pokemon": n, "confidence": round(c, 4)} for n, c in top],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
