"""Save PE-Core-L's numbers for the crops of every prepared clip of one split.

With --lora, the fine-tuned model's score for each clip is saved as well.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from deepfake_detector.ai_image import describe_crops, load_backbone
from deepfake_detector.ai_video import AIVideoNet, read_crops, score_clips
from deepfake_detector.data import read_manifest

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", default="manifests/ai_video.csv")
parser.add_argument("--split", required=True)
parser.add_argument("--clips", required=True, help="folder of .npz files from prepare_ai_video")
parser.add_argument("--lora", help="lora.pt from train_ai_video_lora")
parser.add_argument("--out", required=True)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
backbone = load_backbone(device)
if args.lora:
    model = AIVideoNet().to(device).eval()
    model.load_state_dict(torch.load(args.lora, map_location=device), strict=False)
paths, numbers, lora = [], {"clean": [], "damaged": []}, {"lora_clean": [], "lora_damaged": []}
for row in read_manifest(args.manifest):
    clip = Path(args.clips) / (row["path"].replace(".zip/", "/") + ".npz")
    if row["split"] != args.split or not clip.exists():
        continue
    with np.load(clip) as arrays:
        crops = {copy: read_crops(arrays, copy) for copy in numbers}
    # a clip shorter than 8 frames has fewer crops; it is left out so every row has 8
    if any(len(c) != 8 for c in crops.values()):
        continue
    paths.append(row["path"])
    for copy, found in crops.items():
        numbers[copy].append(describe_crops(backbone, found).astype(np.float16))
        if args.lora:
            lora[f"lora_{copy}"].append(score_clips(model, [found])[0])
    if len(paths) % 500 == 0:
        print(f"{len(paths)} clips described", flush=True)

arrays = {k: np.stack(v) for k, v in numbers.items()}
if args.lora:
    arrays |= {k: np.array(v) for k, v in lora.items()}
np.savez(args.out, path=np.array(paths), **arrays)
print(f"{len(paths)} clips, saved {args.out}")
