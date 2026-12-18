"""Score the prepared clips of one split with the lip-sync model, both copies of each clip."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from deepfake_detector.data import read_manifest
from deepfake_detector.lip_sync import (
    MOUTH_FRAMES,
    WINDOW,
    LipSyncNet,
    read_mouths,
    score_windows,
)

parser = argparse.ArgumentParser()
parser.add_argument("--split", required=True, choices=["VAL", "TEST"])
parser.add_argument("--clips", required=True, help="folder of .npz files from prepare_lipsync")
parser.add_argument("--weights", required=True, help="lip_sync.pt from train_lipsync")
parser.add_argument("--out", required=True)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = LipSyncNet().to(device).eval()
model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))

rows = []
for clip in read_manifest("manifests/lipsync.csv"):
    path = Path(args.clips) / Path(clip["path"]).with_suffix(".npz")
    if clip["split"] != args.split or not path.exists():
        continue
    with np.load(path) as arrays:
        arrays = dict(arrays)
    for copy in ("clean", "damaged"):
        if f"{copy}_sizes" not in arrays:
            continue
        points = arrays[f"{copy}_points"].astype(np.float32)
        # only the frames the model looks at are decoded
        starts = np.linspace(0, len(points) - WINDOW, 3).astype(int)
        used = sorted({int(s + f) for s in starts for f in MOUTH_FRAMES})
        mouths = np.zeros((len(points), 96, 96, 3), dtype=np.uint8)
        mouths[used] = read_mouths(arrays, copy, used)
        mouth, movement = score_windows(model, mouths, points).mean(0)
        rows.append(
            {
                "path": clip["path"],
                "label": clip["label"],
                "source": clip["source"],
                "copy": copy,
                "mouth": round(float(mouth), 5),
                "movement": round(float(movement), 5),
            }
        )

with open(args.out, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print(f"{len(rows)} copies scored, saved {args.out}")
