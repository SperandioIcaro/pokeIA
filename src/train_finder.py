"""Treina o localizador: acha ONDE está o Pokémon na imagem da câmera (quem ele é continua com o pokemon.tflite).

  python src/train_finder.py --data dataset3d --fundos fundos        -> models/finder.tflite

--data     pastas por Pokémon com PNG de fundo transparente (os zips do gerador3d). JPEG e PNG opaco são ignorados.
--fundos   pasta com fotos quaisquer SEM Pokémon (ex.: algumas centenas de imagens do COCO).

Não precisa marcar nada à mão: o script cola os desenhos em cenas inventadas (foto, tela de PC, carta, folha), então já
sabe em quais pixels o Pokémon está. Ele só aprende "isto é um Pokémon", então serve também para os que ainda não viu.
"""
import argparse
import io
import itertools
import random
import time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from common import MODEL_DIR
from finder import GRAY, HEIGHT, WIDTH

MASK = (WIDTH // 2, HEIGHT // 2)
arts, scenes = [], []  # preenchidos antes de abrir os processos, que herdam as listas


# ---------- cenas inventadas ----------
def color(rng, lo=0, hi=255):
    return tuple(rng.randint(lo, hi) for _ in range(3))


def photo(rng, w, h):
    img = Image.open(rng.choice(scenes)).convert("RGB")
    k = max(w / img.width, h / img.height) * rng.uniform(1, 1.8)
    img = img.resize((int(img.width * k) + 1, int(img.height * k) + 1), Image.BILINEAR)
    x, y = rng.randint(0, img.width - w), rng.randint(0, img.height - h)
    return img.crop((x, y, x + w, y + h))


def paint_page(rng, img, box):
    """Página, janela ou folha: cor lisa com texto, botões e às vezes uma foto que não é de Pokémon."""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    back = rng.choice([color(rng, 215), color(rng, 215), color(rng, 0, 50), color(rng)])
    d.rectangle(box, fill=back)
    ink = (30, 30, 30) if sum(back) > 380 else (225, 225, 225)
    for _ in range(rng.randint(0, 4)):  # blocos de texto
        x, y = rng.randint(x0, x1), rng.randint(y0, y1)
        font = ImageFont.load_default(rng.randint(6, 18))
        for line in range(rng.randint(1, 5)):
            text = "".join(rng.choice("abcdefghi jklmnop qrstuv ") for _ in range(rng.randint(4, 34)))
            d.text((x, y + line * 14), text, fill=ink, font=font)
    for _ in range(rng.randint(0, 3)):  # botões, barras e ícones
        x, y = rng.randint(x0, x1), rng.randint(y0, y1)
        shape = rng.choice([d.rectangle, d.ellipse])
        shape((x, y, x + rng.randint(6, 90), y + rng.randint(6, 40)), fill=color(rng))
    if rng.random() < 0.2:
        w, h = rng.randint(30, 90), rng.randint(30, 90)
        img.paste(photo(rng, w, h), (rng.randint(x0, x1), rng.randint(y0, y1)))


def paint_card(rng, img, box):
    """Moldura em volta do desenho, como numa carta."""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    a, b = rng.randint(3, 14), rng.randint(4, 30)
    d.rounded_rectangle((x0 - a, y0 - b, x1 + a, y1 + b * rng.randint(1, 4)), 6, fill=color(rng, 60))
    if rng.random() < 0.5:
        d.rectangle(box, fill=color(rng, 60))
    else:
        img.paste(photo(rng, x1 - x0, y1 - y0), (x0, y0))


def moire(rng, a):
    """Ondas coloridas que aparecem ao fotografar uma tela."""
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for c in range(3):
        fx, fy, bend = rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(-0.002, 0.002)
        a[..., c] *= 1 + rng.uniform(0.01, 0.08) * np.sin(fx * xx + fy * yy + bend * xx * yy)


def tilt(rng, img, mask):
    """Celular torto: a mesma perspectiva na imagem e na máscara."""
    w, h = img.size
    j = rng.uniform(0, 0.16)
    src = [(x + rng.uniform(-j, j) * w, y + rng.uniform(-j, j) * h) for x, y in ((0, 0), (w, 0), (w, h), (0, h))]
    rows = []
    for (x, y), (u, v) in zip(((0, 0), (w, 0), (w, h), (0, h)), src):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
    k = np.linalg.solve(np.array(rows, float), np.array(src, float).reshape(-1))
    fill = color(rng)
    return (img.transform((w, h), Image.PERSPECTIVE, k, Image.BILINEAR, fillcolor=fill),
            mask.transform((w, h), Image.PERSPECTIVE, k, Image.BILINEAR))


def make_scene(seed):
    """-> imagem (HEIGHT, WIDTH, 3) e máscara (HEIGHT/2, WIDTH/2), uint8."""
    rng = random.Random(seed)
    w, h = (WIDTH, HEIGHT) if rng.random() < 0.75 else (WIDTH, WIDTH)  # câmera em pé ou foto quadrada
    img, mask = photo(rng, w, h), Image.new("L", (w, h))
    kind = rng.choice(["photo", "page", "page", "page", "card"])
    if kind == "page":
        if rng.random() < 0.5:
            paint_page(rng, img, (0, 0, w, h))
        else:
            x, y = rng.randint(-20, w // 3), rng.randint(-20, h // 3)
            paint_page(rng, img, (x, y, x + rng.randint(w // 2, w), y + rng.randint(h // 3, h)))
    count = rng.choices([0, 1, 2, 3], [12, 74, 9, 5])[0]
    for _ in range(count):
        art = Image.open(rng.choice(arts)).convert("RGBA")
        side = w * (rng.uniform(0.14, 1.1) if count == 1 else rng.uniform(0.14, 0.5))
        k = side / max(art.size)
        art = art.resize((max(2, int(art.width * k)), max(2, int(art.height * k))),
                         Image.NEAREST if max(art.size) < 100 and rng.random() < 0.6 else Image.BILINEAR)
        if rng.random() < 0.5:
            art = art.transpose(Image.FLIP_LEFT_RIGHT)
        if rng.random() < 0.3:
            art = art.rotate(rng.uniform(-25, 25), Image.BILINEAR, expand=True)
        cx, cy = w * rng.uniform(0.15, 0.85), h * rng.uniform(0.15, 0.85)
        x, y = int(cx - art.width / 2), int(cy - art.height / 2)
        if kind == "card":
            m = rng.randint(2, 16)
            paint_card(rng, img, (x - m, y - m, x + art.width + m, y + art.height + m))
        img.paste(art, (x, y), art)
        mask.paste(255, (x, y), art.getchannel("A").point(lambda v: 255 * (v > 90)))
    if count == 0 and kind == "card":
        x, y = rng.randint(10, w // 2), rng.randint(10, h // 2)
        paint_card(rng, img, (x, y, x + rng.randint(40, 100), y + rng.randint(40, 120)))
    if rng.random() < 0.7:
        img, mask = tilt(rng, img, mask)
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.6)))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.4, 1.3))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.25))
    a = np.asarray(img, np.float32) * np.array([rng.uniform(0.8, 1.15) for _ in range(3)], np.float32) * rng.uniform(0.45, 1.15)
    if rng.random() < 0.5:
        moire(rng, a)
    a += np.random.default_rng(seed).normal(0, rng.uniform(0, 7), a.shape).astype(np.float32)
    buf = io.BytesIO()
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=rng.randint(35, 90))
    top = (HEIGHT - h) // 2
    full = Image.new("RGB", (WIDTH, HEIGHT), (GRAY,) * 3)
    full.paste(Image.open(buf), (0, top))
    full_mask = Image.new("L", (WIDTH, HEIGHT))
    full_mask.paste(mask, (0, top))
    return np.asarray(full), np.asarray(full_mask.resize(MASK, Image.BOX))


# ---------- modelo ----------
def build_model():
    from tensorflow import keras
    L = keras.layers
    inp = keras.Input((HEIGHT, WIDTH, 3))
    base = keras.applications.MobileNetV2(input_tensor=L.Rescaling(1 / 127.5, offset=-1)(inp), alpha=0.5, include_top=False)
    for layer in base.layers:  # as médias do modelo pronto já são boas; recalcular com lotes pequenos só atrapalha
        if isinstance(layer, L.BatchNormalization):
            layer.trainable = False

    def norm():
        return L.BatchNormalization(momentum=0.9)  # treino curto: acompanha mais rápido
    skips = [base.get_layer(n).output for n in
             ("block_13_expand_relu", "block_6_expand_relu", "block_3_expand_relu", "block_1_expand_relu")]
    x = L.Conv2D(96, 1, use_bias=False)(base.output)
    # contexto da imagem toda: separa "o desenho na página" de "a página"
    x = L.ReLU()(norm()(L.Add()([x, L.Conv2D(96, 1)(L.GlobalAveragePooling2D(keepdims=True)(x))])))
    for skip, n in zip(skips, (80, 56, 32, 24)):
        x = L.UpSampling2D(interpolation="bilinear")(x)
        x = L.Concatenate()([x, L.Conv2D(n, 1, use_bias=False)(skip)])
        for _ in range(2):
            x = L.ReLU()(norm()(L.SeparableConv2D(n, 3, padding="same", use_bias=False)(x)))
    return keras.Model(inp, L.Conv2D(1, 1, activation="sigmoid", dtype="float32")(x))


def loss_fn(y, p):
    """Erro por pixel + sobreposição, para Pokémon pequeno pesar tanto quanto um grande."""
    from tensorflow import keras
    ops = keras.ops
    y = ops.cast(y, "float32")
    p = ops.clip(p, 1e-5, 1 - 1e-5)
    bce = -ops.mean(y * ops.log(p) + (1 - y) * ops.log(1 - p), axis=(1, 2, 3))
    inter = ops.sum(y * p, axis=(1, 2, 3))
    total = ops.sum(y, axis=(1, 2, 3)) + ops.sum(p, axis=(1, 2, 3))
    return bce + 0.5 * (1 - (2 * inter + 20) / (total + 20))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--fundos", required=True)
    ap.add_argument("--passos", type=int, default=5000)
    ap.add_argument("--lote", type=int, default=24)
    ap.add_argument("--processos", type=int, default=2, help="processos que montam as cenas")
    ap.add_argument("--out", default=str(MODEL_DIR / "finder.tflite"))
    args = ap.parse_args()

    for folder in args.data:
        for p in sorted(Path(folder).glob("*/*.png")):
            with Image.open(p) as im:
                if "A" in im.getbands() or "transparency" in im.info:
                    arts.append(p)
    scenes.extend(sorted(p for p in Path(args.fundos).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}))
    print(f"{len(arts)} desenhos com fundo transparente, {len(scenes)} fundos")
    if not arts or not scenes:
        raise SystemExit("Faltam desenhos ou fundos. Confira --data e --fundos.")

    # os processos abrem antes do TensorFlow, que não gosta de ser copiado
    with Pool(args.processos) as pool:
        train(args, pool)


def batches(pool, size, seeds):
    """Lotes de cenas, sempre com alguns prontos na fila."""
    images, masks = [], []
    waiting = deque(pool.apply_async(make_scene, (s,)) for s in itertools.islice(seeds, size * 4))
    while waiting:
        image, mask = waiting.popleft().get()
        for s in itertools.islice(seeds, 1):
            waiting.append(pool.apply_async(make_scene, (s,)))
        images.append(image)
        masks.append(mask)
        if len(images) == size:
            yield np.stack(images).astype(np.float32), np.stack(masks)[..., None].astype(np.float32) / 255
            images, masks = [], []


def overlap(model, data):
    """Média de sobreposição (IoU) nas cenas com Pokémon, e em quantas cenas vazias ele "viu" algum."""
    ious, ghosts = [], []
    for x, y in data:
        pred, true = model.predict_on_batch(x) > 0.5, y > 0.5
        for p, t in zip(pred, true):
            if t.sum() > 20:
                ious.append((p & t).sum() / (p | t).sum())
            elif not t.any():
                ghosts.append(p.mean() > 0.005)
    return np.mean(ious), np.mean(ghosts) if ghosts else 0


def train(args, pool):
    import tensorflow as tf
    from tensorflow import keras

    # cenas de conferência: números de sorteio que o treino nunca usa
    check = list(batches(pool, 32, iter(range(10**9, 10**9 + 320))))
    model = build_model()
    schedule = keras.optimizers.schedules.CosineDecay(2e-4, args.passos, alpha=0.02, warmup_target=1.5e-3, warmup_steps=200)
    model.compile(keras.optimizers.AdamW(schedule, weight_decay=1e-4), loss_fn)
    start = time.time()
    for step, (x, y) in enumerate(batches(pool, args.lote, itertools.count()), 1):
        loss = model.train_on_batch(x, y)  # média desde a última conferência
        if step % 250 == 0 or step == args.passos:
            iou, ghosts = overlap(model, check)
            print(f"passo {step}/{args.passos}  erro {float(loss):.3f}  sobreposição {iou:.3f}  vazias erradas {ghosts:.0%}  "
                  f"{(time.time() - start) / 60:.0f} min", flush=True)
            model.reset_metrics()
            save(tf, model, args.out)
        if step == args.passos:
            break
    print(f"Pronto: {args.out}")


def save(tf, model, path):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]  # metade do tamanho, mesma resposta
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(converter.convert())


if __name__ == "__main__":
    main()
