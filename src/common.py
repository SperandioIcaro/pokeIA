"""Utilidades compartilhadas (sem TensorFlow): dataset, split sem vazamento e labels."""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

IMG_SIZE = 160
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
GRAY = 128  # cor de fundo usada em treino (val) e inferência -> tem que ser a mesma

RENDER_PREFIX = "3d_"  # imagens feitas pelo gerador3d (3d_0001.png)

# Nomes do pacote datasettemp que não são os da PokeAPI (1ª geração). Sem isso, cada um viraria duas classes.
ALIASES = {"nidoran♀": "nidoran-f", "nidoran♂": "nidoran-m", "farfetch-d": "farfetchd", "mr.-mime": "mr-mime"}

_AUG = re.compile(r"_aug\d+", re.I)


def source_id(path):
    """Sprite de origem: '012_aug3.png' e '012.png' -> '012' (mesmo grupo)."""
    return _AUG.sub("", Path(path).stem)


def resolve_dataset_dir(dataset_dir=DATASET_DIR):
    """Aceita dataset/<classe>/ e também dataset/pokemon/<classe>/ (como no README)."""
    d = Path(dataset_dir)
    subs = [p for p in d.iterdir() if p.is_dir()]
    if len(subs) == 1 and subs[0].name == "pokemon":
        return subs[0]
    return d


def class_name(folder):
    """'Aipom' e 'aipom' são o mesmo Pokémon -> 'aipom' (minúsculo, hífen no lugar de espaço/_),
    que é o formato da PokeAPI. Sem isso o Linux trata as duas pastas como classes diferentes."""
    name = folder.strip().lower().replace(" ", "-").replace("_", "-")
    return ALIASES.get(name, name)


def list_dataset(dataset_dirs=DATASET_DIR):
    """Aceita uma pasta ou várias (ex.: dataset + datasettemp).
    Pastas de Pokémon com o mesmo nome nos dois pacotes viram UMA classe só.
    -> (classes ordenadas, [(caminho, indice_da_classe), ...])"""
    if isinstance(dataset_dirs, (str, Path)):
        dataset_dirs = [dataset_dirs]
    dirs = [resolve_dataset_dir(d) for d in dataset_dirs]
    classes = sorted({class_name(p.name) for d in dirs for p in d.iterdir() if p.is_dir()})
    index = {c: i for i, c in enumerate(classes)}
    items = []
    for d in dirs:
        for cls_dir in sorted(p for p in d.iterdir() if p.is_dir()):
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in IMG_EXTS and not p.name.startswith("."):
                    items.append((str(p), index[class_name(cls_dir.name)]))
    return classes, items


def cap_per_class(items, max_per_class, seed=42):
    """Limita imagens por classe (sorteio fixo). 0/None = sem limite."""
    if not max_per_class:
        return items
    rng = random.Random(seed)
    by = defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    out = []
    for _, lst in sorted(by.items()):
        lst = sorted(lst)
        rng.shuffle(lst)
        out.extend(lst[:max_per_class])
    return out


def group_split(items, val_frac=0.2, seed=42):
    """Split por sprite de origem e por classe.

    Cópias aumentadas (_augN) ficam do mesmo lado que o original. Sem isso, a
    acurácia de validação fica inflada (a rede "já viu" a imagem no treino).
    Imagens do gerador3d vão todas para o treino: são o mesmo modelo de vários ângulos,
    e a validação só diz algo útil se for feita com imagens de verdade.
    """
    rng = random.Random(seed)
    by_class = defaultdict(lambda: defaultdict(list))
    for path, y in items:
        by_class[y][source_id(path)].append(path)
    train, val = [], []
    for y, groups in sorted(by_class.items()):
        renders = sorted(k for k in groups if k.startswith(RENDER_PREFIX))
        train.extend((p, y) for k in renders for p in groups[k])
        keys = sorted(k for k in groups if not k.startswith(RENDER_PREFIX))
        rng.shuffle(keys)
        n_val = max(1, round(len(keys) * val_frac)) if len(keys) > 1 or (keys and renders) else 0
        val_keys = set(keys[:n_val])
        for k in keys:
            (val if k in val_keys else train).extend((p, y) for p in groups[k])
    return train, val


def save_labels(classes, out_dir=MODEL_DIR):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "class_names.json").write_text(json.dumps(classes, ensure_ascii=False, indent=1), "utf-8")


def load_labels(path=MODEL_DIR / "class_names.json"):
    return json.loads(Path(path).read_text("utf-8"))
