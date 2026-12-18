"""Cut frame crops out of E5's clips, clean and damaged, for one split.

AIGVDBench clips are read straight out of its zips on Hugging Face, so the zips are never
downloaded whole. Run again with the same --out to continue after a stopped session.
"""

import argparse
import random
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import HfFileSystem

from deepfake_detector.ai_video import cut_frame_crops
from deepfake_detector.damage import damage_video
from deepfake_detector.data import read_manifest
from deepfake_detector.media import MediaError
from deepfake_detector.utils import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--split", required=True)
parser.add_argument("--per-source", type=int, help="only this many clips of each source, to try")
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--out", required=True, help="folder for one .npz per clip")
args = parser.parse_args()

config = load_config("configs/ai_video.yaml")
rows = [r for r in read_manifest(config["manifest"]) if r["split"] == args.split]
if args.per_source:
    picked, taken = [], Counter()
    for row in rows:
        taken[row["source"]] += 1
        if taken[row["source"]] <= args.per_source:
            picked.append(row)
    rows = picked
fs = HfFileSystem()
opened = threading.local()


def fetch_clip(path, folder):
    """Copy one clip to `folder`; each thread keeps the zips it has opened."""
    target = Path(folder) / Path(path).name
    if path.startswith("ugc/"):
        url = f"https://storage.googleapis.com/{config['ugc_bucket']}/{path.removeprefix('ugc/')}"
        with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as f:
            shutil.copyfileobj(response, f)
        return target
    zip_name, member = path.split(".zip/")
    zips = opened.__dict__.setdefault("zips", {})
    if zip_name not in zips:
        remote = f"datasets/{config['repo']}@{config['revision']}/AIGVDBench/{zip_name}.zip"
        zips[zip_name] = zipfile.ZipFile(fs.open(remote, block_size=2**20))
    target.write_bytes(zips[zip_name].read(member))
    return target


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
            clean = fetch_clip(row["path"], folder)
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
        jpegs = [cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel() for c in found]
        arrays[f"{name}_crops"] = np.concatenate(jpegs)
        arrays[f"{name}_sizes"] = np.array([len(j) for j in jpegs])
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **arrays)
    return "ok"


start = time.perf_counter()
results = Counter()
with ThreadPoolExecutor(args.workers) as pool:
    for i, (row, result) in enumerate(zip(rows, pool.map(prepare_clip, rows), strict=True), 1):
        results[row["source"], result] += 1
        if i % 200 == 0 or i == len(rows):
            rate = (time.perf_counter() - start) / i
            print(f"{i}/{len(rows)} clips, {rate:.2f} s per clip", flush=True)
for (source, result), count in sorted(results.items()):
    print(f"{source}: {result}: {count}")
