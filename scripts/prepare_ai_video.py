"""Cut frame crops out of E5's clips, clean and damaged, for one split.

AIGVDBench clips are read straight out of its zips on Hugging Face, so the zips are never
downloaded whole. With --root, the clips are read from a local folder instead (used for DF26).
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

from deepfake_detector.ai_video import CROP_QUALITY, cut_frame_crops, fetch_clip
from deepfake_detector.damage import damage_video
from deepfake_detector.data import read_manifest
from deepfake_detector.media import MediaError
from deepfake_detector.utils import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", help="instead of the one in configs/ai_video.yaml")
parser.add_argument("--root", help="folder that already holds the clips")
parser.add_argument("--split", required=True)
parser.add_argument("--per-source", type=int, help="only this many clips of each source, to try")
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--out", required=True, help="folder for one .npz per clip")
args = parser.parse_args()

config = load_config("configs/ai_video.yaml")
manifest = args.manifest or config["manifest"]
rows = [r for r in read_manifest(manifest) if r["split"] == args.split]
if args.per_source:
    picked, taken = [], Counter()
    for row in rows:
        taken[row.get("source", row["label"])] += 1
        if taken[row.get("source", row["label"])] <= args.per_source:
            picked.append(row)
    rows = picked


def pick_damage(row):
    """TRAIN gets a random size and quality, so neither is a clue; the rest the WhatsApp copy.

    No training fake is above 544p, so the reals are not left at 720p either.
    """
    if args.split != "TRAIN":
        return {}
    rng = random.Random(row["path"])
    return {"side": rng.choice([360, 480]), "crf": rng.randint(23, 36)}


def prepare_clip(row):
    target = Path(args.out) / (row["path"].replace(".zip/", "/") + ".npz")
    if target.exists():
        return "done before"
    with tempfile.TemporaryDirectory() as folder:
        try:
            if args.root:
                clean = Path(args.root) / row["path"]
            else:
                clean = fetch_clip(row["path"], folder, config)
            damaged = Path(folder) / "damaged.mp4"
            damage_video(clean, damaged, **pick_damage(row))
            crops = {
                name: cut_frame_crops(path)
                for name, path in [("clean", clean), ("damaged", damaged)]
            }
        except MediaError as e:
            return str(e)
        except subprocess.CalledProcessError:
            return "ffmpeg could not read the video"
    arrays = {}
    for name, found in crops.items():
        quality = [cv2.IMWRITE_JPEG_QUALITY, CROP_QUALITY]
        jpegs = [cv2.imencode(".jpg", c, quality)[1].ravel() for c in found]
        arrays[f"{name}_crops"] = np.concatenate(jpegs)
        arrays[f"{name}_sizes"] = np.array([len(j) for j in jpegs])
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **arrays)
    return "ok"


start = time.perf_counter()
results = Counter()
with ThreadPoolExecutor(args.workers) as pool:
    for i, (row, result) in enumerate(zip(rows, pool.map(prepare_clip, rows), strict=True), 1):
        # DF26 has no source column, so its clips are counted by label
        results[row.get("source", row["label"]), result] += 1
        if i % 200 == 0 or i == len(rows):
            rate = (time.perf_counter() - start) / i
            print(f"{i}/{len(rows)} clips, {rate:.2f} s per clip", flush=True)
for (source, result), count in sorted(results.items()):
    print(f"{source}: {result}: {count}")
