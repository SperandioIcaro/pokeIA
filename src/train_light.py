"""Treino leve: MobileNetV3-Small congelado + cabeça pequena -> exporta TFLite.

  python src/train_light.py                       # treina só a cabeça (rápido, roda em CPU)
  python src/train_light.py --data dataset datasettemp   # junta dois pacotes de imagens
  python src/train_light.py --finetune 30         # + ajusta as últimas 30 camadas (opcional)
  python src/train_light.py --quant float16       # none | dynamic (padrão) | float16

Saídas em models/: pokemon.tflite, pokemon.keras, class_names.json
"""
import argparse
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image

from pathlib import Path

from common import (DATASET_DIR, GRAY, IMG_SIZE, MODEL_DIR, cap_per_class,
                    group_split, list_dataset, save_labels)

SEED = 42
AUTOTUNE = tf.data.AUTOTUNE
L = tf.keras.layers


# ----------------------------- dados -----------------------------
def load_rgba(path):
    """Carrega qualquer imagem como RGBA float (PNG mantém transparência)."""
    raw = tf.io.read_file(path)
    is_png = tf.strings.regex_full_match(tf.strings.lower(path), r".*\.png")

    def png():
        return tf.io.decode_png(raw, channels=4)

    def other():
        rgb = tf.io.decode_image(raw, channels=3, expand_animations=False)
        alpha = tf.fill(tf.concat([tf.shape(rgb)[:2], [1]], 0), tf.constant(255, tf.uint8))
        return tf.concat([rgb, alpha], -1)

    img = tf.cond(is_png, png, other)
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


def make_ds(items, train, batch):
    ds = tf.data.Dataset.from_tensor_slices(([p for p, _ in items], [y for _, y in items]))
    if train:
        ds = ds.shuffle(len(items), seed=SEED, reshuffle_each_iteration=True)
    ds = (ds.map(lambda p, y: prepare(p, y, train), num_parallel_calls=AUTOTUNE)
            .apply(tf.data.experimental.ignore_errors())
            .batch(batch))
    if train:
        aug = augmenter()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    else:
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
    a = ap.parse_args()

    globals()["IMG_SIZE"] = a.img_size  # as funções de dados/modelo leem esse valor
    tf.keras.utils.set_random_seed(SEED)
    for d in a.data:
        if not Path(d).is_dir():
            sys.exit(f"Pasta não encontrada: {d} (rode o comando na raiz do projeto, ao lado de src/).")
    classes, items = list_dataset(a.data)
    if len(classes) < 2 or not items:
        sys.exit(f"Dataset inválido em {a.data} (precisa de >=2 pastas de classe com imagens).")
    train, val = group_split(items, a.val_frac, SEED)
    train = cap_per_class(train, a.max_per_class, SEED)
    print(f"{len(classes)} classes | treino {len(train)} | validação {len(val)} (split por sprite, sem vazamento)")
    if not val:
        sys.exit("Sem imagens de validação: cada classe precisa de pelo menos 2 sprites originais.")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_labels(classes, out)
    train_ds, val_ds = make_ds(train, True, a.batch), make_ds(val, False, a.batch)

    model, base = build_model(len(classes))
    compile_model(model, 1e-3)
    print(f"\n[1/2] Treinando só a cabeça ({model.count_params()/1e6:.2f}M parâmetros no total)")
    model.fit(train_ds, validation_data=val_ds, epochs=a.epochs, callbacks=callbacks(), verbose=2)

    if a.finetune > 0:
        print(f"\n[2/2] Ajuste fino das últimas {a.finetune} camadas")
        unfreeze_top(base, a.finetune)
        compile_model(model, 1e-4)
        model.fit(train_ds, validation_data=val_ds, epochs=a.ft_epochs, callbacks=callbacks(), verbose=2)

    _, acc, top3 = model.evaluate(val_ds, verbose=0)
    print(f"\nKeras  -> val acc {acc*100:.1f}% | top-3 {top3*100:.1f}%")
    model.save(out / "pokemon.keras")

    tflite = out / "pokemon.tflite"
    export_tflite(model, a.quant, tflite)
    a1, a3, ms = eval_tflite(tflite, val, classes)
    print(f"TFLite -> val acc {a1*100:.1f}% | top-3 {a3*100:.1f}% | {ms:.1f} ms/imagem | {tflite.stat().st_size/1e6:.2f} MB ({a.quant})")
    print("Se o acc do TFLite ficar bem abaixo do Keras, tente --quant float16.")
    print("Obs.: sprites de gerações diferentes são parecidos, então esse número ainda é otimista para fotos reais.")


if __name__ == "__main__":
    main()
