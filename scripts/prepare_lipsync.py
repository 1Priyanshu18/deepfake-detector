"""Cut the mouths and face points out of LipSync-A clips, clean and damaged, for one split.

Run again with the same --out to continue after a stopped session.
"""

import argparse
import random
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from deepfake_detector.damage import damage_video
from deepfake_detector.data import read_manifest, spread_groups
from deepfake_detector.lip_sync import fetch_landmarker, prepare_talking
from deepfake_detector.media import MediaError
from deepfake_detector.scrfd import HF_REPO, SCRFD
from deepfake_detector.utils import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--split", required=True, choices=["TRAIN", "VAL", "TEST"])
parser.add_argument("--groups", type=int, help="only this many groups, for a timing run")
parser.add_argument("--scrfd", default=HF_REPO, help="local scrfd_10g.pth, if there is one")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--out", required=True, help="folder for one .npz per clip")
args = parser.parse_args()

config = load_config("configs/lipsync.yaml")
rows = [r for r in read_manifest(config["manifest"]) if r["split"] == args.split]
if args.groups:
    rows = spread_groups(rows, args.groups)
detector = SCRFD(args.scrfd, device="cuda" if torch.cuda.is_available() else "cpu")
landmarker = fetch_landmarker()


def pick_damage(row):
    """VAL and TEST get the WhatsApp copy; TRAIN gets a mix, so quality is no clue there."""
    if args.split != "TRAIN":
        return {}
    rng = random.Random(row["path"])
    return {"side": rng.choice([240, 360, 480]), "crf": rng.randint(23, 36)}


def save_clip(target, people):
    """Only the largest person: the clips show one speaker."""
    arrays = {}
    for name, found in people.items():
        if found:
            jpegs = [cv2.imencode(".jpg", m, [1, 95])[1].ravel() for m in found[0].mouths]
            arrays[f"{name}_mouths"] = np.concatenate(jpegs)
            arrays[f"{name}_sizes"] = np.array([len(j) for j in jpegs])
            arrays[f"{name}_points"] = found[0].points.astype(np.float16)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **arrays)


def prepare_clip(row):
    target = Path(args.out) / Path(row["path"]).with_suffix(".npz")
    if target.exists():
        return "done before"
    sketch = row["source"] == "IP_LAP" and row["label"] == "fake"
    with tempfile.TemporaryDirectory() as folder:
        try:
            clean = hf_hub_download(
                config["repo"],
                row["path"],
                repo_type="dataset",
                revision=config["revision"],
                local_dir=folder,
            )
            damaged = Path(folder) / "damaged.mp4"
            damage_video(clean, damaged, **pick_damage(row))
            people = {
                name: prepare_talking(path, detector, landmarker, right_half=sketch)
                for name, path in [("clean", clean), ("damaged", damaged)]
            }
        except MediaError as e:
            return str(e)
        except subprocess.CalledProcessError:
            return "ffmpeg could not read the video"
    if not any(people.values()):
        return "no face followed for long enough"
    save_clip(target, people)
    return "ok" if all(people.values()) else "only one of clean and damaged"


start = time.perf_counter()
results = Counter()
with ThreadPoolExecutor(args.workers) as pool:
    for i, (row, result) in enumerate(zip(rows, pool.map(prepare_clip, rows), strict=True), 1):
        results[row["label"], result] += 1
        if i % 100 == 0 or i == len(rows):
            rate = (time.perf_counter() - start) / i
            print(f"{i}/{len(rows)} clips, {rate:.2f} s per clip", flush=True)
for (label, result), count in sorted(results.items()):
    print(f"{label}: {result}: {count}")
