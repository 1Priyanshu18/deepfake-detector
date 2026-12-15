"""Score TwinD's own example videos and compare with the AUROC its authors report (81.2 %).

Get the example first (not committed, its frames come from Celeb-DF-v2 and DF26):
    git clone --depth 1 --filter=blob:none --sparse https://github.com/yermandy/TwinD data/twind
    git -C data/twind sparse-checkout set example
"""

import argparse
from pathlib import Path

import cv2
from sklearn.metrics import roc_auc_score

from deepfake_detector.face_swap import load_twind, score_crops

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/twind/example")
args = parser.parse_args()

model = load_twind()
labels, scores = [], []
for label, name in enumerate(["real", "fake"]):
    for folder in sorted((Path(args.data) / name).iterdir()):
        crops = [cv2.imread(str(p)) for p in sorted(folder.glob("*.png"))]
        score = score_crops(model, crops).mean()
        labels.append(label)
        scores.append(score)
        print(f"{name}  {score:.5f}  {folder.name}")

print(f"\nVideo-level AUROC: {100 * roc_auc_score(labels, scores):.1f} % ({len(labels)} videos)")
