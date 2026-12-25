"""Treino leve: MobileNetV3-Small congelado + cabeça pequena -> exporta TFLite.

  python src/train_light.py                       # treina só a cabeça (rápido, roda em CPU)
  python src/train_light.py --data dataset datasettemp   # junta dois pacotes de imagens
  python src/train_light.py --finetune 30         # + ajusta as últimas 30 camadas (opcional)
  python src/train_light.py --geracoes 1 2        # só as duas primeiras gerações (251 Pokémon)
  python src/train_light.py --fundos pasta_de_fotos   # cola os Pokémon em fotos de verdade durante o treino
  python src/train_light.py --quant float16       # none | dynamic (padrão) | float16

Saídas em models/: pokemon.tflite, pokemon.keras, class_names.json
"""
import argparse
import io
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from pathlib import Path

from common import (DATASET_DIR, GENERATIONS, GRAY, IMG_SIZE, MODEL_DIR, cap_per_class,
                    drop_unreadable, group_split, list_dataset, names_of, open_rgba, save_labels)

SEED = 42
AUTOTUNE = tf.data.AUTOTUNE
L = tf.keras.layers


# ----------------------------- dados -----------------------------
def load_rgba(path):
    """Carrega qualquer imagem como RGBA float (mantém a transparência)."""
    img = tf.numpy_function(lambda p: np.asarray(open_rgba(p.decode())), [path], tf.uint8)
    img.set_shape([None, None, 4])
    return tf.cast(img, tf.float32)


def prepare(path, y, train):
    """Achata a transparência num fundo (aleatório no treino, cinza na validação),
    mantém a proporção e completa com a mesma cor. Saída 0..255, sem normalizar:
    o MobileNetV3 já tem o pré-processamento dentro do modelo."""
    rgba = load_rgba(path)
    bg = tf.random.uniform([3], 0.0, 255.0) if train else tf.fill([3], float(GRAY))
    a = rgba[..., 3:] / 255.0
    rgb = rgba[..., :3] * a + bg * (1.0 - a)
    padded = tf.image.resize_with_pad(tf.concat([rgb, tf.ones_like(a)], -1),
                                      IMG_SIZE, IMG_SIZE, antialias=True)
    pa = padded[..., 3:]
    img = padded[..., :3] * pa + bg * (1.0 - pa)
    img.set_shape([IMG_SIZE, IMG_SIZE, 3])
    return img, y


def load_backgrounds(folder, limit=2000):
    """Fotos de fundo já cortadas em quadrado e na memória (uint8). As últimas 10% ficam só para a validação."""
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:limit]
    if len(paths) < 20:
        sys.exit(f"Poucas fotos de fundo em {folder}: {len(paths)} (precisa de pelo menos 20).")

    def load(p):
        try:
            with Image.open(p) as im:
                return np.asarray(ImageOps.fit(im.convert("RGB"), (IMG_SIZE, IMG_SIZE), Image.BILINEAR))
        except OSError:
            return None
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        photos = [x for x in pool.map(load, paths) if x is not None]
    n = max(1, len(photos) // 10)
    return photos[:-n], photos[-n:]


def paste_on_photo(path, photos, rng):
    """Imita uma foto: Pokémon em tamanho, posição e inclinação variados sobre um fundo real, com luz,
    foco e compressão de câmera. Só serve para imagem com fundo transparente."""
    s = IMG_SIZE
    fg = open_rgba(path)
    fg = fg.crop(fg.getchannel("A").getbbox())
    if rng.random() < 0.5:
        fg = ImageOps.mirror(fg)
    fg = fg.rotate(rng.uniform(-20, 20), resample=Image.BILINEAR, expand=True)
    k = s * rng.uniform(0.45, 1.0) / max(fg.size)
    fg = fg.resize((max(1, round(fg.width * k)), max(1, round(fg.height * k))), Image.BILINEAR)
    img = Image.fromarray(photos[rng.integers(len(photos))])
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    img.paste(fg, tuple(int(rng.integers(0, max(1, s - d + 1))) for d in fg.size), fg)
    for effect in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        img = effect(img).enhance(rng.uniform(0.65, 1.3))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, s / 160)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(rng.integers(50, 95)))
    return np.asarray(Image.open(buf).convert("RGB"), np.float32)


def has_transparency(path):
    alpha = open_rgba(path).getchannel("A")
    return alpha.getextrema()[0] < 128 and alpha.getbbox() is not None


def photo_val_set(items, photos):
    """Uma foto simulada (sempre a mesma) para cada imagem transparente da validação."""
    out = []
    for i, (p, y) in enumerate(items):
        if has_transparency(p):
            out.append((paste_on_photo(p, photos, np.random.default_rng(i)), y))
    return out


def augmenter():
    kw = dict(fill_mode="constant", fill_value=float(GRAY))
    return tf.keras.Sequential([
        L.RandomFlip("horizontal"),
        L.RandomRotation(0.08, **kw),
        L.RandomZoom((-0.25, 0.1), **kw),
        L.RandomTranslation(0.1, 0.1, **kw),
        L.RandomContrast(0.25),
        L.RandomBrightness(0.2, value_range=(0, 255)),
    ])


def make_ds(items, train, batch, photos=None, photo_frac=0.6):
    """photos: fundos para o treino. Uma parte das imagens (photo_frac) vira foto simulada a cada época."""
    columns = ([p for p, _ in items], [y for _, y in items])
    if train:
        if photos is None:
            transparent = [False] * len(items)
        else:
            with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
                transparent = list(pool.map(lambda it: has_transparency(it[0]), items))
            print(f"{sum(transparent)} de {len(items)} imagens de treino têm fundo transparente e vão para fotos simuladas")
        columns += (transparent,)
    ds = tf.data.Dataset.from_tensor_slices(columns)
    if train:
        ds = ds.shuffle(len(items), seed=SEED, reshuffle_each_iteration=True)
    if train:
        aug = augmenter()

        def simple(p, y):
            x, y = prepare(p, y, True)
            return aug(x, training=True), y

        def example(p, y, transparent):
            if photos is None:
                return simple(p, y)

            def photo():
                seed = tf.random.uniform([], 0, 2**31 - 1, tf.int32)
                x = tf.numpy_function(lambda q, s: paste_on_photo(q.decode(), photos, np.random.default_rng(s)),
                                      [p, seed], tf.float32)
                x.set_shape([IMG_SIZE, IMG_SIZE, 3])
                return x, y
            return tf.cond(transparent & (tf.random.uniform([]) < photo_frac), photo, lambda: simple(p, y))

        ds = ds.map(example, num_parallel_calls=AUTOTUNE).batch(batch)
    else:
        ds = ds.map(lambda p, y: prepare(p, y, False), num_parallel_calls=AUTOTUNE).batch(batch)
        ds = ds.cache()  # validação é determinística -> pode cachear
    return ds.prefetch(AUTOTUNE)


# ----------------------------- modelo -----------------------------
def build_model(n_classes):
    base = tf.keras.applications.MobileNetV3Small(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet",
        pooling="avg", include_preprocessing=True)  # espera pixels 0..255
    base.trainable = False
    inp = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = base(inp, training=False)  # BatchNorm do backbone fica em modo inferência
    x = L.Dropout(0.25)(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out), base


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(3, name="top3")],
    )


def callbacks():
    return [
        tf.keras.callbacks.EarlyStopping("val_accuracy", mode="max", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=2),
    ]


def unfreeze_top(base, n):
    base.trainable = True
    for layer in base.layers[:-n]:
        layer.trainable = False
    for layer in base.layers:  # BatchNorm sempre congelada (lotes pequenos desestabilizam)
        if isinstance(layer, L.BatchNormalization):
            layer.trainable = False


# ----------------------------- export / checagem -----------------------------
def export_tflite(model, quant, path):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if quant != "none":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        if quant == "float16":
            conv.target_spec.supported_types = [tf.float16]
    path.write_bytes(conv.convert())


def eval_tflite(tflite_path, val_items, classes):
    """Mede o modelo exportado pelo MESMO caminho de produção (PIL + TFLite)."""
    from classifier import Classifier
    clf = Classifier(tflite_path)
    ok1 = ok3 = 0
    t = []
    for p, y in val_items:
        t0 = time.perf_counter()
        names = [n for n, _ in clf.predict(Image.open(p), top_k=3)]
        t.append(time.perf_counter() - t0)
        ok1 += names[0] == classes[y]
        ok3 += classes[y] in names
    n = max(len(val_items), 1)
    return ok1 / n, ok3 / n, float(np.mean(t)) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[str(DATASET_DIR)],
                    help="uma ou mais pastas de dataset, ex.: --data dataset datasettemp")
    ap.add_argument("--out", default=str(MODEL_DIR), help="pasta de saída do modelo (padrão: models/)")
    ap.add_argument("--img-size", type=int, default=IMG_SIZE, help="menor = mais leve (128 ou 96)")
    ap.add_argument("--max-per-class", type=int, default=0, help="limita imagens de treino por Pokémon (0 = todas)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--finetune", type=int, default=0, help="nº de camadas finais do backbone para ajustar (0 = não)")
    ap.add_argument("--ft-epochs", type=int, default=8)
    ap.add_argument("--quant", choices=["none", "dynamic", "float16"], default="dynamic")
    ap.add_argument("--geracoes", type=int, nargs="+", choices=sorted(GENERATIONS), default=[],
                    help="treina só com essas gerações, ex.: --geracoes 1 2 (sem isso: todas as pastas)")
    ap.add_argument("--gen1", action="store_true", help="o mesmo que --geracoes 1")
    ap.add_argument("--fundos", help="pasta com fotos quaisquer (sem Pokémon) para usar de fundo no treino")
    a = ap.parse_args()

    globals()["IMG_SIZE"] = a.img_size  # as funções de dados/modelo leem esse valor
    tf.keras.utils.set_random_seed(SEED)
    for d in a.data:
        if not Path(d).is_dir():
            sys.exit(f"Pasta não encontrada: {d} (rode o comando na raiz do projeto, ao lado de src/).")
    wanted = names_of(a.geracoes or ([1] if a.gen1 else []))
    classes, items = list_dataset(a.data, wanted)
    items = drop_unreadable(items)
    if len(classes) < 2 or not items:
        sys.exit(f"Dataset inválido em {a.data} (precisa de >=2 pastas de classe com imagens).")
    count = Counter(y for _, y in items)
    empty = [c for i, c in enumerate(classes) if not count[i]]
    if empty:
        sys.exit(f"Sem nenhuma imagem boa (apague a pasta ou ponha imagens): {', '.join(empty)}")
    if wanted and len(classes) < len(wanted):
        print(f"ATENÇÃO: faltam {len(wanted) - len(classes)} Pokémon: {', '.join(sorted(wanted - set(classes)))}")
    few = sorted((count[i], c) for i, c in enumerate(classes) if count[i] < 10)
    if few:
        print(f"{len(few)} Pokémon com menos de 10 imagens: {', '.join(f'{c} ({n})' for n, c in few[:30])}")
    train, val = group_split(items, a.val_frac, SEED)
    train = cap_per_class(train, a.max_per_class, SEED)
    print("GPU:", ", ".join(g.name for g in tf.config.list_physical_devices("GPU")) or "nenhuma (treinando na CPU)")
    print(f"{len(classes)} classes | treino {len(train)} | validação {len(val)} (split por sprite, sem vazamento)")
    if not val:
        sys.exit("Sem imagens de validação: cada classe precisa de pelo menos 2 sprites originais.")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_labels(classes, out)
    photos = val_photos = None
    if a.fundos:
        photos, val_photos = load_backgrounds(a.fundos)
        print(f"{len(photos)} fotos de fundo no treino e {len(val_photos)} na validação")
    train_ds, clean_ds = make_ds(train, True, a.batch, photos), make_ds(val, False, a.batch)
    val_ds, sim_ds = clean_ds, None
    sim = photo_val_set(val, val_photos) if a.fundos else []
    if sim:  # com fundos, o treino escolhe a melhor época olhando as imagens limpas E as fotos simuladas
        sim_ds = tf.data.Dataset.from_tensor_slices(
            (np.stack([x for x, _ in sim]), np.array([y for _, y in sim], np.int32))).batch(a.batch)
        val_ds = clean_ds.concatenate(sim_ds)

    model, base = build_model(len(classes))
    compile_model(model, 1e-3)
    print(f"\n[1/2] Treinando só a cabeça ({model.count_params()/1e6:.2f}M parâmetros no total)")
    model.fit(train_ds, validation_data=val_ds, epochs=a.epochs, callbacks=callbacks(), verbose=2)

    if a.finetune > 0:
        print(f"\n[2/2] Ajuste fino das últimas {a.finetune} camadas")
        unfreeze_top(base, a.finetune)
        compile_model(model, 1e-4)
        model.fit(train_ds, validation_data=val_ds, epochs=a.ft_epochs, callbacks=callbacks(), verbose=2)

    _, acc, top3 = model.evaluate(clean_ds, verbose=0)
    print(f"\nKeras  -> val acc {acc*100:.1f}% | top-3 {top3*100:.1f}%")
    if sim_ds is not None:
        _, sim_acc, sim_top3 = model.evaluate(sim_ds, verbose=0)
        print(f"Fotos simuladas -> val acc {sim_acc*100:.1f}% | top-3 {sim_top3*100:.1f}%")
    model.save(out / "pokemon.keras")

    tflite = out / "pokemon.tflite"
    export_tflite(model, a.quant, tflite)
    try:
        a1, a3, ms = eval_tflite(tflite, val, classes)
    except ImportError as e:  # o modelo já está salvo; só não dá para medir o .tflite aqui
        sys.exit(f"Modelo salvo em {out}, mas não deu para medir o .tflite: {e}")
    print(f"TFLite -> val acc {a1*100:.1f}% | top-3 {a3*100:.1f}% | {ms:.1f} ms/imagem | {tflite.stat().st_size/1e6:.2f} MB ({a.quant})")
    print("Se o acc do TFLite ficar bem abaixo do Keras, tente --quant float16.")
    print("Obs.: sprites de gerações diferentes são parecidos, então esse número ainda é otimista para fotos reais.")


if __name__ == "__main__":
    main()
