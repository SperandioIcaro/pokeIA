"""Inferência leve com TFLite (sem precisar do TensorFlow completo).

Funciona com qualquer um destes pacotes instalado (nessa ordem):
  ai-edge-litert  |  tflite-runtime  |  tensorflow
"""
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from common import GRAY, IMG_SIZE, MODEL_DIR, load_labels

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        try:  # TensorFlow novo removeu tf.lite.Interpreter; versões antigas ainda têm
            from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
        except ImportError:
            raise ImportError(
                "Falta o runtime do TFLite. Instale: pip install ai-edge-litert "
                "(se não houver pacote para o seu Python, use Python 3.12 num venv separado)."
            )


def flatten(img):
    """Corrige a rotação da câmera (EXIF) e troca transparência por cinza. Saída: RGB."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (GRAY, GRAY, GRAY, 255))
        bg.alpha_composite(img)
        img = bg
    return img.convert("RGB")


def letterbox(img, size=IMG_SIZE):
    """Mesmo pré-processo do treino: mantém proporção e completa com cinza. Saída: RGB size x size (0..255)."""
    return ImageOps.pad(flatten(img), (size, size), method=Image.BILINEAR,
                        color=(GRAY, GRAY, GRAY), centering=(0.5, 0.5))


class Classifier:
    def __init__(self, model_path=None, labels_path=None, threads=2):
        model_path = Path(model_path or MODEL_DIR / "pokemon.tflite")
        if not model_path.exists():
            raise FileNotFoundError(f"Modelo não encontrado: {model_path}. Rode: python src/train_light.py")
        # class_names.json fica na mesma pasta do modelo, salvo pelo train_light.py
        self.labels = load_labels(labels_path or model_path.parent / "class_names.json")
        self.interp = Interpreter(model_path=str(model_path), num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.size = int(self.inp["shape"][1])
        n_out = int(self.out["shape"][-1])
        if n_out != len(self.labels):  # trocou um arquivo e esqueceu o outro: os nomes sairiam errados
            raise ValueError(f"O modelo tem {n_out} classes, mas class_names.json tem {len(self.labels)} nomes. "
                             "Copie pokemon.tflite e class_names.json do mesmo treino.")
        self._lock = threading.Lock()  # o interpreter não é thread-safe

    def predict(self, img, top_k=3):
        """img: PIL.Image -> [(nome, probabilidade 0..1), ...] ordenado."""
        # O modelo já traz o pré-processamento dentro (espera 0..255). NÃO dividir por 255.
        x = np.asarray(letterbox(img, self.size), dtype=np.float32)[None]
        with self._lock:
            self.interp.set_tensor(self.inp["index"], x)
            self.interp.invoke()
            probs = self.interp.get_tensor(self.out["index"])[0]
        order = np.argsort(probs)[::-1][:top_k]
        return [(self.labels[i], float(probs[i])) for i in order]
