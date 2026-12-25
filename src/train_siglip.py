"""Treino forte: SigLIP (Google, licença Apache 2.0) + camada final treinada com as suas imagens -> TFLite.

O SigLIP já viu milhões de imagens da internet e reconhece Pokémon até em foto de tela. Aqui ele fica congelado e só
a camada final é treinada, começando pelos nomes dos Pokémon. O modelo sai com ~95 MB e roda na mesma API.

  pip install sentencepiece
  python src/train_siglip.py --data dataset --geracoes 1 --fundos pasta_de_fotos

Baixa ~760 MB na primeira vez. Saídas em models/: pokemon.tflite e class_names.json
"""
import argparse
import io
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from classifier import Classifier, letterbox
from common import (DATASET_DIR, GENERATIONS, MODEL_DIR, REAL_PREFIX, RENDER_PREFIX, ROOT, drop_unreadable, group_split,
                    list_dataset, names_of, open_rgba, save_labels, source_id)

SEED = 42
SIZE, DIM, HEADS, BLOCKS = 224, 768, 12, 12
WEIGHTS_URL = "https://storage.googleapis.com/big_vision/siglip/webli_en_b16_224_63724782.npz"
VOCAB_URL = "https://storage.googleapis.com/t5-data/vocabs/cc_en.32000/sentencepiece.model"
PROMPTS = ("{}, a pokemon", "a photo of {} pokemon", "pokemon card of {}")
SPOKEN = {"nidoran-f": "nidoran female", "nidoran-m": "nidoran male", "mr-mime": "mr. mime", "farfetchd": "farfetch'd",
          "mime-jr": "mime jr.", "porygon-z": "porygon-z", "ho-oh": "ho-oh", "deoxys-normal": "deoxys",
          "wormadam-plant": "wormadam", "giratina-altered": "giratina", "shaymin-land": "shaymin",
          "basculin-red-striped": "basculin", "darmanitan-standard": "darmanitan", "frillish-male": "frillish",
          "jellicent-male": "jellicent", "tornadus-incarnate": "tornadus", "thundurus-incarnate": "thundurus",
          "landorus-incarnate": "landorus", "keldeo-ordinary": "keldeo", "meloetta-aria": "meloetta"}
SCALE = 50.0
L = tf.keras.layers


# ----------------------------- SigLIP -----------------------------
def gelu(x):
    return tf.nn.gelu(x, approximate=True)


class Attention(L.Layer):
    def build(self, _):
        for n in "qkvo":
            setattr(self, n, (self.add_weight(name=n + "_kernel", shape=(DIM, DIM)),
                              self.add_weight(name=n + "_bias", shape=(DIM,))))

    def call(self, x, context=None):
        context = x if context is None else context
        d = DIM // HEADS

        def split(t, w):
            t = tf.reshape(tf.matmul(t, w[0]) + w[1], (-1, t.shape[1], HEADS, d))
            return tf.transpose(t, (0, 2, 1, 3))
        q, k, v = split(x, self.q), split(context, self.k), split(context, self.v)
        out = tf.matmul(tf.nn.softmax(tf.matmul(q, k, transpose_b=True) * d ** -0.5), v)
        out = tf.reshape(tf.transpose(out, (0, 2, 1, 3)), (-1, x.shape[1], DIM))
        return tf.matmul(out, self.o[0]) + self.o[1]


class Constant(L.Layer):
    """Vetor aprendido: soma na entrada (posição) ou devolve repetido por imagem (consulta final)."""
    def __init__(self, tokens, add, **kw):
        super().__init__(**kw)
        self.tokens, self.add = tokens, add

    def build(self, _):
        self.w = self.add_weight(name="w", shape=(1, self.tokens, DIM))

    def call(self, x):
        return x + self.w if self.add else tf.zeros_like(x[:, :1]) + self.w


def norm():
    return L.LayerNormalization(epsilon=1e-6)


def mlp():
    return L.Dense(DIM * 4, activation=gelu), L.Dense(DIM)


def load_attention(layer, get):
    weights = []
    for n in ("query", "key", "value"):
        weights += [get(n + "/kernel").reshape(DIM, DIM), get(n + "/bias").reshape(DIM)]
    layer.set_weights(weights + [get("out/kernel").reshape(DIM, DIM), get("out/bias")])


def load_block(z, path, norms, dense):
    for i, n in enumerate(norms):
        n.set_weights([z[f"{path}/LayerNorm_{i}/scale"], z[f"{path}/LayerNorm_{i}/bias"]])
    for i, d in enumerate(dense):
        d.set_weights([z[f"{path}/MlpBlock_0/Dense_{i}/kernel"], z[f"{path}/MlpBlock_0/Dense_{i}/bias"]])


def transformer(x, z, path):
    """Monta os 12 blocos e devolve a saída e uma função que carrega os pesos."""
    blocks = []
    for _ in range(BLOCKS):
        n1, att, n2, (d1, d2) = norm(), Attention(), norm(), mlp()
        x = x + att(n1(x))
        x = x + d2(d1(n2(x)))
        blocks.append(((n1, n2), att, (d1, d2)))
    last = norm()

    def load():
        for i, (norms, att, dense) in enumerate(blocks):
            p = f"{path}/encoderblock_{i}"
            load_block(z, p, norms, dense)
            load_attention(att, lambda k: z[f"{p}/MultiHeadDotProductAttention_0/{k}"])
        last.set_weights([z[f"{path}/encoder_norm/scale"], z[f"{path}/encoder_norm/bias"]])
    return last(x), load


def image_encoder(z):
    """Imagem 0..255 -> vetor de 768 números com tamanho 1."""
    tokens = (SIZE // 16) ** 2
    inp = tf.keras.Input((SIZE, SIZE, 3))
    patch, position, probe = L.Conv2D(DIM, 16, 16), Constant(tokens, True), Constant(1, False)
    x = position(L.Reshape((tokens, DIM))(patch(L.Rescaling(1 / 127.5, -1)(inp))))
    x, load = transformer(x, z, "params/img/Transformer")
    att, n, (d1, d2) = Attention(), norm(), mlp()
    q = att(probe(x), x)
    q = L.Reshape((DIM,))(q + d2(d1(n(q))))
    model = tf.keras.Model(inp, L.UnitNormalization()(q))
    load()
    head = "params/img/MAPHead_0"
    patch.set_weights([z["params/img/embedding/kernel"], z["params/img/embedding/bias"]])
    position.set_weights([z["params/img/pos_embedding"]])
    probe.set_weights([z[head + "/probe"]])
    load_attention(att, lambda k: z[f"{head}/MultiHeadDotProductAttention_0/{k}"])
    load_block(z, head, (n,), (d1, d2))
    return model


def name_vectors(z, vocab, classes):
    """O que o SigLIP entende por cada nome de Pokémon: ponto de partida da camada final."""
    import sentencepiece
    sp = sentencepiece.SentencePieceProcessor(str(vocab))
    inp = tf.keras.Input((64, DIM))
    out, load = transformer(inp, z, "params/txt/Encoder_0")
    model = tf.keras.Model(inp, out)
    load()
    total = 0
    for prompt in PROMPTS:
        ids = [sp.encode(prompt.format(SPOKEN.get(c, c.replace("-", " "))).lower())[:63] for c in classes]
        ids = np.array([i + [1] * (64 - len(i)) for i in ids])
        x = z["params/txt/Embed_0/embedding"][ids] + z["params/txt/pos_embedding"]
        v = model.predict(x, batch_size=32, verbose=0)[:, -1] @ z["params/txt/head/kernel"] + z["params/txt/head/bias"]
        total = total + v / np.linalg.norm(v, axis=1, keepdims=True)
    return (total / np.linalg.norm(total, axis=1, keepdims=True)).astype(np.float32)


# ----------------------------- fotos simuladas -----------------------------
def load_photos(folder, limit=2000):
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:limit]

    def load(p):
        try:
            with Image.open(p) as im:
                return ImageOps.fit(im.convert("RGB"), (320, 320), Image.BILINEAR)
        except OSError:
            return None
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        photos = [x for x in pool.map(load, paths) if x is not None]
    if len(photos) < 20:
        sys.exit(f"Poucas fotos de fundo em {folder}: {len(photos)} (precisa de pelo menos 20).")
    return photos


def scaled(im, side):
    k = side / max(im.size)
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR)


def color(rng, lo=0, hi=255):
    return tuple(int(v) for v in rng.integers(lo, hi + 1, 3))


def page(fg, rng):
    """O Pokémon numa página ou carta: fundo liso, faixas de texto e às vezes uma moldura."""
    w, h = int(rng.integers(260, 520)), int(rng.integers(260, 520))
    base = [(255, 255, 255), (28, 28, 30), color(rng)][rng.choice(3, p=[0.5, 0.2, 0.3])]
    out = Image.new("RGB", (w, h), base)
    d = ImageDraw.Draw(out)
    ink = (90, 90, 90) if sum(base) > 380 else (170, 170, 170)
    for _ in range(int(rng.integers(0, 9))):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        d.rectangle((x, y, x + int(rng.integers(20, 200)), y + int(rng.integers(3, 12))), fill=ink)
    if rng.random() < 0.4:
        d.rectangle((0, 0, w - 1, h - 1), outline=color(rng), width=int(rng.integers(6, 20)))
    fg = scaled(fg, min(w, h) * rng.uniform(0.5, 0.95))
    out.paste(fg, (int(rng.integers(0, w - fg.width + 1)), int(rng.integers(0, h - fg.height + 1))), fg)
    return out.convert("RGBA")


def tilt(im, rng, amount=0.12):
    """Perspectiva: puxa cada canto um pouco para dentro."""
    w, h = im.size
    quad = [(rng.uniform(0, amount) * w, rng.uniform(0, amount) * h) for _ in range(4)]
    dst = [quad[0], (w - quad[1][0], quad[1][1]), (w - quad[2][0], h - quad[2][1]), (quad[3][0], h - quad[3][1])]
    rows, rhs = [], []
    for (x, y), (u, v) in zip(dst, [(0, 0), (w, 0), (w, h), (0, h)]):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    return im.transform((w, h), Image.PERSPECTIVE, np.linalg.solve(np.array(rows), np.array(rhs)), Image.BILINEAR)


def is_real(path):
    return Path(path).name.startswith(REAL_PREFIX)


def real_view(path, rng):
    """Foto de verdade: já tem fundo e tela, então só varia um pouco o enquadramento e a luz."""
    im = open_rgba(path).convert("RGB")
    k = rng.uniform(0.85, 1.0)
    w, h = int(im.width * k), int(im.height * k)
    x, y = int(rng.integers(0, im.width - w + 1)), int(rng.integers(0, im.height - h + 1))
    im = im.crop((x, y, x + w, y + h)).rotate(rng.uniform(-6, 6), resample=Image.BILINEAR)
    for effect in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        im = effect(im).enhance(rng.uniform(0.85, 1.15))
    return np.asarray(letterbox(im, SIZE), np.uint8)


def limit_groups(items, limit, renders=12):
    """No máximo "limit" imagens de cada grupo api_... por Pokémon (animações têm centenas de quadros parecidos)
    e no máximo "renders" imagens 3D: são o mesmo modelo em vários ângulos."""
    groups, rng = {}, np.random.default_rng(SEED)
    for p, y in items:
        name = Path(p).name
        key = source_id(p) if name.startswith("api_") else RENDER_PREFIX if name.startswith(RENDER_PREFIX) else p
        key = (y, key)
        groups.setdefault(key, []).append((p, y))
    out = []
    for (_, key), group in groups.items():
        top = renders if key == RENDER_PREFIX else limit
        keep = range(len(group)) if len(group) <= top else sorted(rng.choice(len(group), top, replace=False))
        out += [group[i] for i in keep]
    return out


def camera_view(path, photos, rng):
    """Uma foto de celular simulada: Pokémon numa tela/carta ou solto na cena, com reflexo, ruído e foco ruim."""
    if is_real(path):
        return real_view(path, rng)
    fg = open_rgba(path)
    fg = fg.crop(fg.getchannel("A").getbbox())
    if rng.random() < 0.3:
        fg = ImageOps.mirror(fg)
    kind = rng.choice(3, p=[0.15, 0.35, 0.5])  # limpa, solta na cena, em tela/carta
    if kind == 0:
        bg = Image.new("RGB", fg.size, color(rng))
        bg.paste(fg, (0, 0), fg)
        return np.asarray(letterbox(bg, SIZE), np.uint8)
    w, h = [(320, 320), (300, 400), (400, 300)][rng.integers(3)]
    scene = ImageOps.fit(photos[rng.integers(len(photos))], (w, h), Image.BILINEAR)
    obj = fg if kind == 1 else page(fg, rng)
    obj = tilt(scaled(obj, max(w, h) * (rng.uniform(0.4, 0.95) if kind == 1 else rng.uniform(0.6, 1.3))), rng)
    obj = obj.rotate(rng.uniform(-15, 15), resample=Image.BILINEAR, expand=True)
    scene.paste(obj, (int((w - obj.width) * rng.uniform(0.2, 0.8)), int((h - obj.height) * rng.uniform(0.2, 0.8))), obj)
    for effect in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        scene = effect(scene).enhance(rng.uniform(0.6, 1.3))
    if rng.random() < 0.6:
        scene = scene.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.6)))
    a = np.asarray(scene, np.float32) * rng.uniform(0.85, 1.12, 3)
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == 2 and rng.random() < 0.5:  # listras que aparecem ao fotografar uma tela (moiré)
        wave = np.sin(xx * rng.uniform(-1.5, 1.5) + yy * rng.uniform(-1.5, 1.5))
        a = a * (1 + rng.uniform(0.02, 0.12) * wave[..., None])
    if rng.random() < 0.5:  # reflexo de luz
        r = rng.uniform(20, 90)
        spot = np.exp(-((xx - rng.uniform(0, w)) ** 2 + (yy - rng.uniform(0, h)) ** 2) / (2 * r * r))
        a = a + rng.uniform(40, 180) * spot[..., None]
    a = a + rng.normal(0, rng.uniform(0, 9), a.shape)
    buf = io.BytesIO()
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(45, 95)))
    im = Image.open(buf)
    # metade inteira (com faixas cinza, como a API faz) e metade cortada no centro
    return np.asarray(letterbox(im, SIZE) if rng.random() < 0.5 else ImageOps.fit(im, (SIZE, SIZE)), np.uint8)


def extract(encoder, items, views, photos, seed, title):
    """Passa várias fotos simuladas de cada imagem pelo SigLIP -> (vetores, classes). Foto real conta 5 vezes mais."""
    jobs = [(p, y, i, v) for i, (p, y) in enumerate(items) for v in range(views * (5 if is_real(p) else 1))]
    feats, step = [], 256
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        def batch(k):
            return list(pool.map(lambda j: camera_view(j[0], photos, np.random.default_rng((seed, j[2], j[3]))),
                                 jobs[k:k + step]))
        for k in range(0, len(jobs), step):
            feats.append(encoder.predict(np.stack(batch(k)).astype(np.float32), batch_size=32, verbose=0))
            if k // step % 10 == 0:
                print(f"  {title}: {min(k + step, len(jobs))}/{len(jobs)}", flush=True)
    return np.concatenate(feats), np.array([j[1] for j in jobs])


# ----------------------------- camada final -----------------------------
def fit_head(x, y, start, steps, keep=0.2, val=None):
    """Ajusta a camada final sem deixar que ela se afaste demais do que o SigLIP já sabe (keep)."""
    w = tf.Variable(start)
    opt = tf.keras.optimizers.Adam(1e-3)
    count = np.bincount(y, minlength=len(start)).clip(1)
    weight = tf.constant((len(y) / len(start) / count)[y] ** 0.5, tf.float32)  # equilibra quem tem poucas imagens
    x, y = tf.constant(x), tf.constant(y)

    @tf.function
    def step(idx):
        with tf.GradientTape() as tape:
            logits = SCALE * tf.matmul(tf.gather(x, idx), w, transpose_b=True)
            ce = tf.keras.losses.sparse_categorical_crossentropy(tf.gather(y, idx), logits, from_logits=True)
            loss = tf.reduce_mean(ce * tf.gather(weight, idx)) + keep * tf.reduce_mean(tf.reduce_sum((w - start) ** 2, 1))
        opt.apply_gradients([(tape.gradient(loss, w), w)])
    rng, best = np.random.default_rng(SEED), (-1, 0, start)
    for s in range(1, steps + 1):
        step(tf.constant(rng.integers(0, len(x), 512)))
        if val is not None and s % 50 == 0:
            acc = np.mean((val[0] @ w.numpy().T).argmax(1) == val[1])
            if acc > best[0]:
                best = (acc, s, w.numpy())
    return best if val is not None else w.numpy()


def temperature(x, y, w):
    """Escala que deixa a confiança mais honesta: entre várias, a que erra menos na validação."""
    def nll(t):
        z = t * (x @ w.T)
        z = z - z.max(1, keepdims=True)
        return -np.mean(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1)))
    return float(min(np.geomspace(5, 200, 60), key=nll))


def download(url, folder):
    path = Path(folder) / url.rsplit("/", 1)[-1]
    if not path.exists():
        print(f"Baixando {path.name}...", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parcial")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[str(DATASET_DIR)], help="uma ou mais pastas de imagens")
    ap.add_argument("--fundos", required=True, help="pasta com fotos quaisquer (sem Pokémon) para usar de fundo")
    ap.add_argument("--out", default=str(MODEL_DIR))
    ap.add_argument("--geracoes", type=int, nargs="+", choices=sorted(GENERATIONS), default=[],
                    help="treina só com essas gerações, ex.: --geracoes 1 2 (sem isso: todas as pastas)")
    ap.add_argument("--vistas", type=int, default=4, help="fotos simuladas por imagem")
    ap.add_argument("--por-grupo", type=int, default=8, help="máximo de imagens de cada grupo api_... por Pokémon")
    ap.add_argument("--renders", type=int, default=12, help="máximo de imagens do gerador 3D por Pokémon")
    ap.add_argument("--passos", type=int, default=2000)
    ap.add_argument("--cache", default=str(ROOT / "siglip"), help="onde guardar os pesos baixados")
    a = ap.parse_args()

    wanted = names_of(a.geracoes)
    classes, items = list_dataset(a.data, wanted)
    items = drop_unreadable(limit_groups(items, a.por_grupo, a.renders))
    items = [(p, y) for p, y in items if open_rgba(p).getchannel("A").getbbox()]
    if len(classes) < 2 or not items:
        sys.exit(f"Dataset inválido em {a.data}.")
    if wanted and len(classes) < len(wanted):
        print(f"ATENÇÃO: faltam {len(wanted) - len(classes)} Pokémon: {', '.join(sorted(wanted - set(classes)))}")
    train, val = group_split(items, 0.2, SEED)
    print("GPU:", ", ".join(g.name for g in tf.config.list_physical_devices("GPU")) or "nenhuma (vai demorar)")
    print(f"{len(classes)} classes | treino {len(train)} | validação {len(val)}")
    photos = load_photos(a.fundos)
    cut = max(1, len(photos) // 10)

    z = np.load(download(WEIGHTS_URL, a.cache))
    start = name_vectors(z, download(VOCAB_URL, a.cache), classes)
    encoder = image_encoder(z)

    xt, yt = extract(encoder, train, a.vistas, photos[:-cut], SEED, "treino")
    xv, yv = extract(encoder, val, 2, photos[-cut:], SEED + 1, "validação")
    zero = np.mean((xv @ start.T).argmax(1) == yv)
    acc, steps, w = fit_head(xt, yt, start, a.passos, val=(xv, yv))
    t = temperature(xv, yv, w)
    print(f"\nFotos simuladas -> antes do treino {zero*100:.1f}% | depois {acc*100:.1f}% (passo {steps})")

    # Modelo final: mesma receita, agora usando também as imagens da validação.
    w = fit_head(np.concatenate([xt, xv]), np.concatenate([yt, yv]), start, max(steps, 50))
    inp = tf.keras.Input((SIZE, SIZE, 3))
    out = L.Dense(len(classes), use_bias=False, activation="softmax", name="pokemon")
    model = tf.keras.Model(inp, out(encoder(inp)))
    out.set_weights([(w * t).T])

    folder = Path(a.out)
    save_labels(classes, folder)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    path = folder / "pokemon.tflite"
    path.write_bytes(conv.convert())
    clf = Classifier(path)
    sample = [items[i][0] for i in np.random.default_rng(SEED).choice(len(items), min(40, len(items)), replace=False)]
    x = np.stack([np.asarray(letterbox(Image.open(p), SIZE), np.float32) for p in sample])
    same = np.mean([classes[k] == clf.predict(Image.open(p), 1)[0][0]
                    for p, k in zip(sample, model.predict(x, verbose=0).argmax(1))])
    print(f"TFLite -> {path.stat().st_size / 1e6:.0f} MB | igual ao original em {same*100:.0f}% de {len(sample)} imagens")
    print(f"Salvo em {folder}")


if __name__ == "__main__":
    main()
