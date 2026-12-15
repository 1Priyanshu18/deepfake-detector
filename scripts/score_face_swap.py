"""Run M0 and TwinD over one split and save a score for every face in every frame.

Run again with the same --out to continue after a stopped session.
"""

import argparse
import csv
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from deepfake_detector.damage import damage_video
from deepfake_detector.data import read_manifest, spread_groups
from deepfake_detector.face_swap import load_twind, score_people
from deepfake_detector.media import MediaError, prepare
from deepfake_detector.scrfd import SCRFD

COLUMNS = ["path", "label", "status", "height", "person", "face_size", "time", "score"]

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", default="manifests/dfdc.csv")
parser.add_argument("--root", required=True, help="folder the manifest paths start from")
parser.add_argument("--split", default="VAL", choices=["VAL", "TEST"])
parser.add_argument("--frames", type=int, default=32)
parser.add_argument("--pairs", type=int, help="only this many real/fake pairs, for a timing run")
parser.add_argument("--damage", action="store_true", help="score WhatsApp-style copies")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--out", required=True)
args = parser.parse_args()

rows = [r for r in read_manifest(args.manifest) if r["split"] == args.split]
if args.pairs:
    rows = spread_groups(rows, args.pairs)
out = Path(args.out)
done = set()
if out.exists():
    with open(out, encoding="utf-8", newline="") as f:
        done = {r["path"] for r in csv.DictReader(f)}
rows = [r for r in rows if r["path"] not in done]

device = "cuda" if torch.cuda.is_available() else "cpu"
faces = SCRFD(device=device)
model = load_twind(device)


def load(row):
    path = Path(args.root) / row["path"]
    with tempfile.TemporaryDirectory() as folder:
        try:
            if args.damage:
                damage_video(path, Path(folder) / "damaged.mp4")
                path = Path(folder) / "damaged.mp4"
            return prepare(path, faces, args.frames, video_frames=1), "ok"
        except MediaError as e:
            return None, str(e)
        except subprocess.CalledProcessError:
            return None, "ffmpeg could not read the video"


labels, scores = [], []
start = time.perf_counter()
out.parent.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(args.workers) as pool, open(out, "a", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
    if not done:
        writer.writeheader()
    for i, (row, (media, status)) in enumerate(zip(rows, pool.map(load, rows), strict=True), 1):
        video = {"path": row["path"], "label": row["label"], "status": status}
        if media:
            video["height"] = media.height
        if media is None or not media.people:
            writer.writerow(video | ({"status": "no face"} if media else {}))
        else:
            video_score, per_person = score_people(model, media.people)
            if video_score is not None:
                labels.append(row["label"] == "fake")
                scores.append(video_score)
            for person, person_scores in zip(media.people, per_person, strict=True):
                face = {"person": person.id, "face_size": round(person.face_size, 1)}
                for t, score in zip(person.times, person_scores, strict=True):
                    writer.writerow(video | face | {"time": round(t, 3), "score": round(score, 5)})
        f.flush()
        if i % 50 == 0 or i == len(rows):
            rate = (time.perf_counter() - start) / i
            print(f"{i}/{len(rows)} videos, {rate:.2f} s per video", flush=True)

print(f"{len(scores)} videos scored, {len(rows) - len(scores)} without a usable face")
if len(set(labels)) == 2:
    print(f"video AUROC: {100 * roc_auc_score(labels, np.array(scores)):.1f} %")
