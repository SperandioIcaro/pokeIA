"""Treino forte: SigLIP (Google, licença Apache 2.0) ajustado com as suas imagens -> TFLite.

O SigLIP já viu milhões de imagens da internet e reconhece Pokémon até em foto de tela. O treino tem três etapas:
  1. camada final: começa pelos nomes dos Pokémon e aprende com o resto do SigLIP congelado;
  2. ajuste fino: a camada final e os 2 últimos blocos do SigLIP aprendem juntos, com fotos simuladas sempre novas;
  3. ajuste final: um pouco mais, agora usando também as imagens que estavam guardadas para medir.

  pip install sentencepiece
  python src/train_siglip.py --data dataset --geracoes 1 --fundos pasta_de_fotos

Baixa ~760 MB na primeira vez e precisa de GPU (numa CPU leva dias). O andamento fica em --partes: se o treino parar,
rode o mesmo comando para continuar. Saídas em models/: pokemon.tflite e class_names.json
"""
import argparse
import contextlib
import hashlib
import io
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from classifier import Classifier, letterbox
from common import (BAD_RENDERS, DATASET_DIR, FORMS, GENERATIONS, MODEL_DIR, REAL_PREFIX, RENDER_PREFIX, ROOT,
                    drop_unreadable, group_split, list_dataset, names_of, open_rgba, save_labels, source_id)

SEED = 42
SIZE, DIM, HEADS, BLOCKS = 224, 768, 12, 12
WEIGHTS_URL = "https://storage.googleapis.com/big_vision/siglip/webli_en_b16_224_63724782.npz"
VOCAB_URL = "https://storage.googleapis.com/t5-data/vocabs/cc_en.32000/sentencepiece.model"
PROMPTS = ("{}, a pokemon", "a photo of {} pokemon", "pokemon card of {}")
# Como o nome é falado, quando é diferente do nome da PokeAPI ("deoxys-normal" -> "deoxys").
SPOKEN = {slug: name for name, slug in FORMS.items()}
SPOKEN |= {"nidoran-f": "nidoran female", "nidoran-m": "nidoran male", "mr-mime": "mr. mime", "mime-jr": "mime jr.",
           "mr-rime": "mr. rime", "farfetchd": "farfetch'd", "sirfetchd": "sirfetch'd", "type-null": "type: null",
           "frillish-male": "frillish", "jellicent-male": "jellicent", "pyroar-male": "pyroar",
           "mimikyu-disguised": "mimikyu", "porygon-z": "porygon-z", "ho-oh": "ho-oh", "jangmo-o": "jangmo-o",
           "hakamo-o": "hakamo-o", "kommo-o": "kommo-o"}
SCALE = 50.0
KEEP = 0.2  # quanto a camada final é puxada de volta para o que o SigLIP já sabe
TUNED = 2  # blocos finais do SigLIP que também aprendem
BATCH = 64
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


def make_plan(items, views, seed):
    """Sorteia "views" fotos simuladas para cada Pokémon, passando por todas as imagens dele antes de repetir.
    Assim quem tem poucas imagens treina tanto quanto quem tem muitas. Foto real entra 5 vezes mais.
    -> [(caminho, classe), ...] embaralhado"""
    by, rng = {}, np.random.default_rng(seed)
    for p, y in items:
        by.setdefault(y, []).extend([p] * (5 if is_real(p) else 1))
    plan = []
    for y, paths in sorted(by.items()):
        turns = [rng.permutation(len(paths)) for _ in range(views // len(paths) + 1)]
        plan += [(paths[i], y) for i in np.concatenate(turns)[:views]]
    return [plan[i] for i in rng.permutation(len(plan))]


def simulate(plan, photos, seed, step):
    """Faz as fotos simuladas em paralelo, "step" por vez, já adiantando as próximas enquanto a GPU trabalha."""
    def one(k):
        return camera_view(plan[k][0], photos, np.random.default_rng((*np.atleast_1d(seed), k)))
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        waiting = []
        for k in range(0, len(plan) + 2 * step, step):
            if k < len(plan):
                waiting.append([pool.submit(one, i) for i in range(k, min(k + step, len(plan)))])
            if len(waiting) > 2 or k >= len(plan):
                if waiting:
                    yield np.stack([f.result() for f in waiting.pop(0)]).astype(np.float32)


class Progress:
    """Guarda o andamento em disco e para o treino, com tudo salvo, quando o tempo acaba."""
    def __init__(self, folder, key, hours):
        self.folder = Path(folder) / hashlib.sha1(repr(key).encode()).hexdigest()[:12]
        self.folder.mkdir(parents=True, exist_ok=True)
        self.start, self.limit = time.time(), hours * 3600

    def load(self, name):
        path = self.folder / f"{name}.npz"
        if not path.exists():
            return None
        with np.load(path) as z:
            return [z[k] for k in z.files]

    def save(self, name, arrays):
        tmp = self.folder / f"{name}.parcial.npz"
        np.savez(tmp, *arrays)
        tmp.replace(self.folder / f"{name}.npz")

    def check(self):
        if self.limit and time.time() - self.start > self.limit:
            print(f"\nTEMPO ESGOTADO: o andamento está em {self.folder.parent}. Rode de novo para continuar.")
            sys.exit(3)


def left(start, done, total):
    minutes = (time.time() - start) / max(done, 1) * (total - done) / 60
    return f"faltam ~{minutes:.0f} min" if minutes >= 1 else "quase lá"


def extract(encoder, plan, photos, seed, title, progress):
    """Passa as fotos simuladas pelo SigLIP -> (vetores, classes). Salva a cada 4096 fotos."""
    part, feats, start, fresh = 4096, [], time.time(), 0
    run = tf.function(lambda x: encoder(x, training=False))
    for n, k in enumerate(range(0, len(plan), part)):
        saved = progress.load(f"{title}_{n:03d}")
        if saved is None:
            # a semente muda com o pedaço, então refazer um pedaço dá o mesmo resultado
            views = simulate(plan[k:k + part], photos, (seed, n), BATCH)
            saved = [np.concatenate([run(tf.constant(x)).numpy() for x in views])]
            progress.save(f"{title}_{n:03d}", saved)
            fresh += len(saved[0])
            done = min(k + part, len(plan))
            print(f"  {title}: {done}/{len(plan)} | {left(start, fresh, fresh + len(plan) - done)}", flush=True)
            progress.check()
        feats.append(saved[0])
    return np.concatenate(feats), np.array([y for _, y in plan])


# ----------------------------- camada final -----------------------------
def fit_head(x, y, start, steps, keep=KEEP, val=None):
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


def split_encoder(encoder, blocks):
    """Separa o SigLIP em duas partes que usam os mesmos pesos: a congelada e a que aprende (últimos blocos)."""
    adds = [op for op in encoder.operations if type(op).__name__ == "Add"]
    assert len(adds) == 2 * BLOCKS + 1, "Versão do TensorFlow diferente da esperada (use 2.16 ou mais nova)."
    middle = adds[2 * (BLOCKS - blocks) - 1].output  # cada bloco tem duas somas
    return tf.keras.Model(encoder.input, middle), tf.keras.Model(middle, encoder.output)


def fine_tune(encoder, w, plan, photos, start, seed, rate, title, progress):
    """Treina juntos a camada final e os últimos blocos do SigLIP. Muda os pesos do encoder; devolve a camada final."""
    body, tail = split_encoder(encoder, TUNED)
    variables, w = tail.trainable_variables, tf.Variable(w)
    opt, opt_w = tf.keras.optimizers.AdamW(rate, weight_decay=0.01), tf.keras.optimizers.Adam(rate * 10)
    opt.build(variables)
    opt_w.build([w])
    state = [*variables, w, *opt.variables, *opt_w.variables]
    steps, first = len(plan) // BATCH, 0
    saved = progress.load(title)
    if saved is not None:
        first = int(saved[0])
        for v, value in zip(state, saved[1:]):
            v.assign(value)

    @tf.function
    def step(x, y, r):
        x = tf.stop_gradient(body(x, training=False))
        with tf.GradientTape() as tape:
            logits = SCALE * tf.matmul(tail(x, training=True), w, transpose_b=True)
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y, logits, from_logits=True))
            total = loss + KEEP * tf.reduce_mean(tf.reduce_sum((w - start) ** 2, 1))
        grads = tape.gradient(total, [*variables, w])
        opt.learning_rate.assign(r)
        opt_w.learning_rate.assign(r * 10)
        opt.apply_gradients(zip(grads[:-1], variables))
        opt_w.apply_gradients([(grads[-1], w)])
        return loss

    began, saved_at, losses = time.time(), time.time(), []
    views = simulate(plan[first * BATCH:steps * BATCH], photos, (seed, first), BATCH)
    for s, x in enumerate(views, first + 1):
        y = np.array([c for _, c in plan[(s - 1) * BATCH:s * BATCH]])
        r = rate * min(1, s / 200) * 0.5 * (1 + np.cos(np.pi * s / steps))  # sobe devagar no começo e desce até zero
        losses.append(float(step(tf.constant(x), tf.constant(y), tf.constant(r, tf.float32))))
        if s % 200 == 0 or s == steps:
            print(f"  {title}: {s}/{steps} | erro {np.mean(losses):.3f} | {left(began, s - first, steps - first)}",
                  flush=True)
            losses = []
        if time.time() - saved_at > 600 or s == steps:
            progress.save(title, [np.array(s), *(v.numpy() for v in state)])
            saved_at = time.time()
            progress.check()
    return w.numpy()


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


def report(title, x, y, w, classes):
    """Acerto nas imagens que ficaram fora do treino, no total e por geração."""
    ok = (x @ w.T).argmax(1) == y
    line = f"{title}: {ok.mean() * 100:.1f}%"
    for g, names in GENERATIONS.items():
        mask = np.array([c in names for c in classes])[y]
        if mask.any():
            line += f" | {g}ª {ok[mask].mean() * 100:.0f}%"
    print(line, flush=True)


def load_items(a):
    wanted = names_of(a.geracoes)
    classes, items = list_dataset(a.data, wanted)
    bad = {classes.index(c) for c in BAD_RENDERS if c in classes}
    items = [(p, y) for p, y in items if not (y in bad and Path(p).name.startswith(RENDER_PREFIX))]
    items = drop_unreadable(limit_groups(items, a.por_grupo, a.renders))
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:  # imagem toda transparente não serve
        visible = list(pool.map(lambda i: open_rgba(i[0]).getchannel("A").getbbox() is not None, items))
    items = [i for i, ok in zip(items, visible) if ok]
    if len(classes) < 2 or not items:
        sys.exit(f"Dataset inválido em {a.data}.")
    empty = {c for i, c in enumerate(classes) if i not in {y for _, y in items}}
    missing = sorted(((wanted or set()) - set(classes)) | empty)
    if missing:
        print(f"ATENÇÃO: faltam imagens de {len(missing)} Pokémon: {', '.join(missing)}")
    if empty:  # pasta vazia: a classe não pode ficar no modelo
        keep = [c for c in classes if c not in empty]
        items = [(p, keep.index(classes[y])) for p, y in items]
        classes = keep
    return classes, sorted(items, key=lambda i: (i[1], Path(i[0]).name, i[0]))  # mesma ordem sempre, para continuar


def export(encoder, w, classes, folder):
    inp = tf.keras.Input((SIZE, SIZE, 3))
    out = L.Dense(len(classes), use_bias=False, activation="softmax", name="pokemon")
    model = tf.keras.Model(inp, out(encoder(inp)))
    out.set_weights([w.T])
    save_labels(classes, folder)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    path = Path(folder) / "pokemon.tflite"
    with contextlib.redirect_stdout(io.StringIO()):  # o conversor imprime centenas de linhas sem utilidade
        path.write_bytes(conv.convert())
    return model, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[str(DATASET_DIR)], help="uma ou mais pastas de imagens")
    ap.add_argument("--fundos", required=True, help="pasta com fotos quaisquer (sem Pokémon) para usar de fundo")
    ap.add_argument("--out", default=str(MODEL_DIR))
    ap.add_argument("--geracoes", type=int, nargs="+", choices=sorted(GENERATIONS), default=[],
                    help="treina só com essas gerações, ex.: --geracoes 1 2 (sem isso: todas as pastas)")
    ap.add_argument("--vistas", type=int, default=400, help="fotos simuladas de cada Pokémon no ajuste fino")
    ap.add_argument("--por-grupo", type=int, default=8, help="máximo de imagens de cada grupo api_... por Pokémon")
    ap.add_argument("--renders", type=int, default=16, help="máximo de imagens do gerador 3D por Pokémon")
    ap.add_argument("--taxa", type=float, default=3e-5, help="velocidade do ajuste fino")
    ap.add_argument("--horas", type=float, default=0, help="para e guarda o andamento depois desse tempo (0: sem limite)")
    ap.add_argument("--partes", default=str(ROOT / "treino_parcial"), help="onde guardar o andamento")
    ap.add_argument("--cache", default=str(ROOT / "siglip"), help="onde guardar os pesos baixados")
    a = ap.parse_args()

    classes, items = load_items(a)
    train, val = group_split(items, 0.2, SEED)
    val = make_plan(val, 8, SEED)
    # se as imagens ou as opções mudarem, o andamento antigo não serve e o treino recomeça
    key = (classes, [(Path(p).parent.name, Path(p).name) for p, _ in items], a.vistas, a.taxa, TUNED, "v4")
    progress = Progress(a.partes, key, a.horas)
    print("GPU:", ", ".join(g.name for g in tf.config.list_physical_devices("GPU")) or "nenhuma (vai demorar dias)")
    print(f"{len(classes)} classes | {len(items)} imagens | treino {len(train)} | medida {len(items) - len(train)}")
    photos = load_photos(a.fundos)
    cut = max(1, len(photos) // 10)
    seen, unseen = photos[:-cut], photos[-cut:]  # a medida usa fundos que o treino nunca viu

    z = np.load(download(WEIGHTS_URL, a.cache))
    start = name_vectors(z, download(VOCAB_URL, a.cache), classes)
    encoder = image_encoder(z)

    print("\nEtapa 1 de 3: camada final", flush=True)
    x, y = extract(encoder, make_plan(train, 40, SEED + 1), seen, SEED + 1, "camada_final", progress)
    xv, yv = extract(encoder, val, unseen, SEED + 2, "medida_antes", progress)
    report("Só com os nomes", xv, yv, start, classes)
    w = fit_head(x, y, start, max(600, 3 * len(classes) // 2))
    report("Com a camada final", xv, yv, w, classes)

    print("\nEtapa 2 de 3: ajuste fino", flush=True)
    w = fine_tune(encoder, w, make_plan(train, a.vistas, SEED + 3), seen, start, SEED + 3, a.taxa,
                  "ajuste_fino", progress)
    xv, yv = extract(encoder, val, unseen, SEED + 2, "medida_depois", progress)
    report("Com o ajuste fino", xv, yv, w, classes)
    t = temperature(xv, yv, w)

    print("\nEtapa 3 de 3: ajuste final, com todas as imagens", flush=True)
    w = fine_tune(encoder, w, make_plan(items, a.vistas // 4, SEED + 4), seen, start, SEED + 4, a.taxa / 3,
                  "ajuste_final", progress)

    model, path = export(encoder, w * t, classes, a.out)
    clf = Classifier(path)
    sample = [items[i][0] for i in np.random.default_rng(SEED).choice(len(items), min(40, len(items)), replace=False)]
    x = np.stack([np.asarray(letterbox(Image.open(p), SIZE), np.float32) for p in sample])
    same = np.mean([classes[k] == clf.predict(Image.open(p), 1)[0][0]
                    for p, k in zip(sample, model.predict(x, verbose=0).argmax(1))])
    size = path.stat().st_size
    print(f"\nTFLite -> {size / 1e6:.1f} MB | igual ao original em {same * 100:.0f}% de {len(sample)} imagens")
    if size > 100 * 2 ** 20:
        print("ATENÇÃO: passou de 100 MB, o GitHub não aceita.")
    print(f"Salvo em {a.out}")


if __name__ == "__main__":
    main()
