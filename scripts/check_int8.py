"""Time each detector at full precision and in int8 on the laptop CPU, and count how often each
changes a VAL verdict compared with the VAL scores its calibration was fitted on.

Downloads its VAL files: DFDC videos from Kaggle, AIGVDBench clips and OpenFake images from
Hugging Face. Writes results/int8_check.json.
"""

import argparse
import copy
import csv
import json
import random
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem

from deepfake_detector.ai_image import score_probe
from deepfake_detector.ai_video import fetch_clip
from deepfake_detector.app import (
    Models,
    score_ai_image,
    score_ai_video,
    score_face_swap,
    sigmoid,
)
from deepfake_detector.damage import damage_image, damage_video
from deepfake_detector.data import read_face_scores, read_manifest
from deepfake_detector.face_swap import combine_people
from deepfake_detector.media import prepare
from deepfake_detector.utils import load_config
from deepfake_detector.verdict import check

DFDC_DATASET = "pranay22077/dfdc-10"
OUT = "results/int8_check.json"

parser = argparse.ArgumentParser()
parser.add_argument("--videos", type=int, default=40, help="DFDC VAL videos for E1")
parser.add_argument("--clips", type=int, default=60, help="AIGVDBench VAL clips for E5")
parser.add_argument("--images", type=int, default=100, help="OpenFake VAL images for E2")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

config = load_config("configs/app.yaml")


def to_int8(model):
    """int8 weights in every Linear layer, where nearly all the work is; the rest stays float."""
    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


full = Models(config)
int8 = copy.copy(full)
int8.twind, int8.backbone, int8.video_net = (
    to_int8(m) for m in (full.twind, full.backbone, full.video_net)
)
models = {"full": full, "int8": int8}
calibration = models["full"].calibration
rng = random.Random(args.seed)


def pick_balanced(paths_by_label, count):
    picked = []
    for paths in paths_by_label.values():
        picked += rng.sample(sorted(paths), min(count // 2, len(paths)))
    return picked


def compare(detector, calibration, saved, path, score):
    """Saved, full and int8 verdicts for one file, and the time each model took."""
    found = {"saved": check(detector, calibration, saved)}
    seconds = {}
    media = prepare(path, models["full"].faces, config["face_frames"], config["video_frames"])
    for name, loaded in models.items():
        start = time.perf_counter()
        found[name] = check(detector, calibration, score(loaded, media))
        seconds[name] = time.perf_counter() - start
    return {k: (v["probability"], v["verdict"]) for k, v in found.items()} | {"seconds": seconds}


def summarize(results):
    def agree(a, b):
        return float(np.mean([r[a][1] == r[b][1] for r in results]))

    gaps = [
        abs(r["int8"][0] - r["full"][0])
        for r in results
        if r["int8"][0] is not None and r["full"][0] is not None
    ]
    return {
        "files": len(results),
        "full_matches_saved": agree("full", "saved"),
        "int8_matches_saved": agree("int8", "saved"),
        "int8_matches_full": agree("int8", "full"),
        "largest_gap_int8_full": max(gaps, default=None),
        "median_gap_int8_full": float(np.median(gaps)) if gaps else None,
        "seconds_full": float(np.mean([r["seconds"]["full"] for r in results])),
        "seconds_int8": float(np.mean([r["seconds"]["int8"] for r in results])),
    }


def check_face_swap(folder):
    saved = {
        "clean": read_face_scores("results/face_swap_dfdc_val_8.csv"),
        "damaged": read_face_scores("results/face_swap_dfdc_val_8_damaged.csv"),
    }
    by_label = {}
    for path, video in saved["clean"].items():
        if video["people"] and path in saved["damaged"]:
            by_label.setdefault(video["label"], []).append(path)
    results = {"clean": [], "damaged": []}
    for path in pick_balanced(by_label, args.videos):
        subprocess.run(
            ["kaggle", "datasets", "download", DFDC_DATASET, "-f", path, "-p", folder, "-q"],
            check=True,
        )
        clean = Path(folder) / Path(path).name
        damaged = Path(folder) / "damaged.mp4"
        damage_video(clean, damaged)
        for version, file in [("clean", clean), ("damaged", damaged)]:
            people = saved[version][path]["people"].values()
            score = combine_people([p["face_size"] for p in people], [p["scores"] for p in people])
            found = compare(
                "e1",
                calibration["face_swap"]["video"],
                score,
                file,
                lambda m, media: score_face_swap(m, media)[0],
            )
            results[version].append(found)
        clean.unlink()
    return results


def check_ai_video(folder):
    rows = read_manifest("manifests/ai_video.csv")
    with open("data/ai_video_lora/val_scores.csv", encoding="utf-8", newline="") as f:
        saved = {r["path"]: r for r in csv.DictReader(f)}
    by_label = {}
    for row in rows:
        if row["split"] == "VAL" and row["path"] in saved:
            by_label.setdefault(row["label"], []).append(row["path"])
    results = {"clean": [], "damaged": []}
    for path in pick_balanced(by_label, args.clips):
        clean = fetch_clip(path, folder, load_config("configs/ai_video.yaml"))
        damaged = Path(folder) / "damaged.mp4"
        damage_video(clean, damaged)
        for version, file in [("clean", clean), ("damaged", damaged)]:
            score = sigmoid(float(saved[path][version]))
            found = compare("e5", calibration["ai_video"], score, file, score_ai_video)
            results[version].append(found)
        clean.unlink()
    return results


def check_ai_image(folder):
    openfake = load_config("configs/openfake.yaml")
    val = np.load("data/openfake_val.npz")
    probe = dict(np.load(config["ai_image_probe"]))
    index = {path: i for i, path in enumerate(val["path"])}
    label = {r["path"]: r["label"] for r in read_manifest("manifests/openfake.csv")}
    part = openfake["splits"]["VAL"]["files"][0]
    remote = f"datasets/{openfake['repo']}@{openfake['revision']}/{part}"
    taken = {"real": 0, "fake": 0}
    results = {"clean": [], "damaged": []}
    with HfFileSystem().open(remote) as f, pq.ParquetFile(f) as parquet:
        for batch in parquet.iter_batches(batch_size=32, columns=["image.bytes", "row_id"]):
            for row in batch.to_pylist():
                path = f"{part}/{row['row_id']}"
                if path not in index or taken[label[path]] >= args.images // 2:
                    continue
                taken[label[path]] += 1
                pixels = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), 1)
                clean, damaged = Path(folder) / "clean.png", Path(folder) / "damaged.png"
                cv2.imwrite(str(clean), pixels)
                cv2.imwrite(str(damaged), damage_image(pixels))
                i = index[path]
                for version, file in [("clean", clean), ("damaged", damaged)]:
                    score = sigmoid(score_probe(probe, val[version][i : i + 1])[0])
                    found = compare("e2", calibration["ai_image"], score, file, score_ai_image)
                    results[version].append(found)
            if min(taken.values()) >= args.images // 2:
                break
    return results


summary = {}
with tempfile.TemporaryDirectory() as folder:
    for name, run in [
        ("e2", check_ai_image),
        ("e5", check_ai_video),
        ("e1", check_face_swap),
    ]:
        start = time.perf_counter()
        results = run(folder)
        summary[name] = {version: summarize(found) for version, found in results.items()}
        print(name, f"{time.perf_counter() - start:.0f} s", json.dumps(summary[name]), flush=True)

with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(summary, f, indent=2)
    f.write("\n")
print(f"saved {OUT}")
