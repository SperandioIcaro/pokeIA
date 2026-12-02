"""Reconhece Pokémon em fotos de uma pasta/arquivos ou pela câmera do PC.

  python src/predict.py                      # tudo em test_images/
  python src/predict.py foto1.png foto2.jpg
  python src/predict.py --camera             # webcam (precisa: pip install opencv-python)
"""
import argparse
import sys
import time
from pathlib import Path

from PIL import Image

from classifier import Classifier
from common import IMG_EXTS, ROOT


def run_files(clf, paths, min_conf):
    for p in paths:
        try:
            top = clf.predict(Image.open(p))
        except Exception as e:  # arquivo ruim não derruba o lote
            print(f"✖ {p.name}: {e}")
            continue
        name, conf = top[0]
        tag = "▶" if conf >= min_conf else "⚠ incerto"
        print(f"{tag} {p.name}: " + " | ".join(f"{n} {c*100:.1f}%" for n, c in top))


def run_camera(clf, min_conf, every=0.5):
    try:
        import cv2
    except ImportError:
        sys.exit("Instale o OpenCV para usar a câmera: pip install opencv-python")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Não consegui abrir a câmera.")
    label, last = "...", 0.0
    print("Aponte para um Pokémon. Pressione 'q' para sair.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        if now - last >= every:  # não precisa classificar todo frame
            last = now
            top = clf.predict(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), top_k=1)
            n, c = top[0]
            label = f"{n} {c*100:.0f}%" if c >= min_conf else f"? ({n} {c*100:.0f}%)"
        cv2.putText(frame, label, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("pokeIA", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--model", type=Path, default=None)
    a = ap.parse_args()

    clf = Classifier(a.model)
    if a.camera:
        run_camera(clf, a.min_conf)
    else:
        files = a.files or sorted(p for p in (ROOT / "test_images").glob("*") if p.suffix.lower() in IMG_EXTS)
        if not files:
            sys.exit("Nenhuma imagem. Passe arquivos ou coloque em test_images/.")
        run_files(clf, files, a.min_conf)
