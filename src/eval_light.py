"""Mede o modelo já treinado (models/pokemon.tflite) no conjunto de validação.
Não precisa de TensorFlow, só do runtime TFLite.

  python src/eval_light.py --data dataset datasettemp
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from classifier import Classifier
from common import DATASET_DIR, MODEL_DIR, class_name, group_split, list_dataset

SEED = 42  # o mesmo do train_light.py -> mesma validação


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[str(DATASET_DIR)])
    ap.add_argument("--model", type=Path, default=MODEL_DIR / "pokemon.tflite")
    ap.add_argument("--val-frac", type=float, default=0.2)
    a = ap.parse_args()

    classes, items = list_dataset(a.data)
    _, val = group_split(items, a.val_frac, SEED)
    clf = Classifier(a.model)
    if {class_name(n) for n in clf.labels} != set(classes):
        sys.exit("As pastas do dataset não batem com models/class_names.json (use os mesmos --data do treino).")

    ok1 = ok3 = 0
    times = []
    for p, y in val:
        t0 = time.perf_counter()
        names = [class_name(n) for n, _ in clf.predict(Image.open(p), top_k=3)]
        times.append(time.perf_counter() - t0)
        ok1 += names[0] == classes[y]
        ok3 += classes[y] in names
    n = max(len(val), 1)
    print(f"{len(classes)} classes | {len(val)} imagens de validação")
    print(f"TFLite -> acc {ok1/n*100:.1f}% | top-3 {ok3/n*100:.1f}% | {np.mean(times)*1000:.1f} ms/imagem "
          f"| {a.model.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
