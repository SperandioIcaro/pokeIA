"""Acha onde está o Pokémon na imagem da câmera, para ninguém precisar centralizar nada (enquadramento automático).

O finder.tflite responde, para cada pontinho da imagem, se ali tem Pokémon. Daqui saem o quadrado que o classificador
analisa e o contorno que o app desenha. Para treinar de novo: train_finder.py.
"""
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from common import GRAY, MODEL_DIR

WIDTH, HEIGHT = 192, 256  # entrada do modelo: em pé, como a câmera do celular
SCALE = 2  # a resposta tem metade do tamanho da entrada
THRESHOLD = 0.5
MIN_AREA = 0.004  # fração da imagem: menor que isso é sujeira
MARGIN = 1.15  # folga em volta do Pokémon, parecida com a das imagens de treino do classificador
CONTOUR_POINTS = 72  # o app espera esta quantidade (src/vision/outline.ts)
DETAIL_POINTS = 12


class Finder:
    def __init__(self, model_path=None, threads=2):
        from classifier import Interpreter
        self.interp = Interpreter(model_path=str(Path(model_path or MODEL_DIR / "finder.tflite")), num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]["index"]
        self.out = self.interp.get_output_details()[0]["index"]
        self._lock = threading.Lock()  # o interpreter não é thread-safe

    def find(self, img):
        """img: PIL.Image RGB -> None ou {"crop": (x0, y0, x1, y1) em pixels da imagem, "outline", "details"}.
        Os pontos de outline e details vão de 0 a 1 na imagem."""
        x = np.asarray(ImageOps.pad(img, (WIDTH, HEIGHT), method=Image.BILINEAR, color=(GRAY,) * 3), np.float32)
        with self._lock:
            self.interp.set_tensor(self.inp, x[None])
            self.interp.invoke()
            prob = self.interp.get_tensor(self.out)[0, ..., 0].copy()
        mask = main_blob(prob)
        if mask is None:
            return None

        # da entrada do modelo (com as faixas cinzas) de volta para a imagem
        k = min(WIDTH / img.width, HEIGHT / img.height)
        left, top = (WIDTH - img.width * k) / 2, (HEIGHT - img.height * k) / 2

        def to_image(points):
            return ((np.asarray(points, float) * SCALE - (left, top)) / k).clip(0, img.size)

        ys, xs = np.nonzero(mask)
        (x0, y0), (x1, y1) = to_image([(xs.min(), ys.min()), (xs.max() + 1, ys.max() + 1)])
        contour = resample(soften(trace(mask)), CONTOUR_POINTS)
        return {
            "crop": square((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * MARGIN, img.size),
            "outline": (to_image(contour) / img.size).round(4).tolist(),
            "details": (to_image(details(x, mask)) / img.size).round(4).tolist(),
        }


def square(cx, cy, side, size):
    """Quadrado inteiro dentro da imagem; perto da borda ele desliza em vez de sair."""
    side = max(1, min(int(round(side)), *size))
    x = int(round(min(max(cx - side / 2, 0), size[0] - side)))
    y = int(round(min(max(cy - side / 2, 0), size[1] - side)))
    return x, y, x + side, y + side


def main_blob(prob):
    """Máscara do Pokémon principal: o maior, com preferência pelo que está perto do centro."""
    on = Image.fromarray((prob > THRESHOLD).astype(np.uint8) * 255)
    # cresce 1 pixel: junta pedaços soltos do mesmo desenho (rabo, chama) e deixa o contorno por fora do traço
    grown = np.asarray(on.filter(ImageFilter.MaxFilter(3))) > 0
    h, w = grown.shape
    free = np.pad(grown, 1).ravel().tolist()  # com borda vazia ninguém sai da imagem
    row = w + 2
    best, best_score = None, 0.0
    for start in np.flatnonzero(np.pad(grown, 1).ravel()).tolist():
        if not free[start]:
            continue
        free[start] = False
        blob = [start]
        for i in blob:  # a lista cresce enquanto é percorrida
            for j in (i - 1, i + 1, i - row, i + row):
                if free[j]:
                    free[j] = False
                    blob.append(j)
        if len(blob) < MIN_AREA * h * w:
            continue
        ys, xs = np.divmod(np.array(blob), row)
        ys, xs = ys - 1, xs - 1
        away = np.hypot(xs.mean() / w - 0.5, ys.mean() / h - 0.5)
        score = prob[ys, xs].sum() * max(0.2, 1 - 1.2 * away)
        if score > best_score:
            best, best_score = (ys, xs), score
    if best is None:
        return None
    mask = np.zeros((h, w), bool)
    mask[best] = True
    return mask


def trace(mask):
    """Dá a volta na mancha pela borda, no sentido horário (algoritmo de Moore). -> [(x, y), ...]"""
    m = np.pad(mask, 1).tolist()
    y0 = next(y for y, line in enumerate(m) if any(line))
    x0 = m[y0].index(True)
    steps = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
    x, y, d, first, path = x0, y0, 0, None, []
    while True:
        # começa olhando à esquerda de quem anda
        d = next((k % 8 for k in range(d + 6, d + 14) if m[y + steps[k % 8][1]][x + steps[k % 8][0]]), None)
        if d is None or ((x, y) == (x0, y0) and d == first):
            return path or [(x - 0.5, y - 0.5)]
        if first is None:
            first = d
        path.append((x - 0.5, y - 0.5))
        x, y = x + steps[d][0], y + steps[d][1]


def soften(path):
    """Tira os degraus de pixel do contorno."""
    p = np.asarray(path, float)
    for _ in range(2):
        p = (np.roll(p, 1, 0) + 2 * p + np.roll(p, -1, 0)) / 4
    return p


def resample(p, count):
    """`count` pontos igualmente espaçados ao longo do contorno fechado."""
    ring = np.vstack([p, p[:1]])
    at = np.concatenate([[0], np.hypot(*np.diff(ring, axis=0).T).cumsum()])
    want = np.arange(count) * at[-1] / count
    return np.stack([np.interp(want, at, ring[:, 0]), np.interp(want, at, ring[:, 1])], 1)


def details(x, mask):
    """Pontos de maior contraste dentro do Pokémon (olhos, bordas), afastados entre si, para o efeito na tela."""
    small = x[::SCALE, ::SCALE]
    edge = np.zeros(mask.shape, np.float32)
    edge[1:-1, 1:-1] = (np.abs(small[1:-1, 2:] - small[1:-1, :-2]) + np.abs(small[2:, 1:-1] - small[:-2, 1:-1])).sum(-1)
    inside = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5))) > 0
    edge[~inside] = 0
    gap = max(3, np.sqrt(mask.sum()) * 0.18)
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
    out = []
    while len(out) < DETAIL_POINTS and edge.max() > 0:
        py, px = np.unravel_index(edge.argmax(), edge.shape)
        out.append((px + 0.5, py + 0.5))
        edge[np.hypot(xx - px, yy - py) < gap] = 0
    return np.array(out).reshape(-1, 2)
