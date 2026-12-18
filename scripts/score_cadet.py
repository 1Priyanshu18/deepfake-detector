"""Score E5's test clips, clean and damaged, with the released CaDet, for the swap table.

Needs a GPU, PyAV and the CaDet code: pip install --no-deps git+https://github.com/showlab/vae-rhythm
"""

import argparse
import csv
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import snapshot_download
from vae_rhythm.cadet.detector import CaDet
from vae_rhythm.cadet.frames import FRAME_IDX, clip_frames

from deepfake_detector.ai_video import fetch_clip
from deepfake_detector.damage import damage_video
from deepfake_detector.data import read_manifest
from deepfake_detector.utils import load_config

CADET_REPO = "Jack97/CaDet"
CADET_REVISION = "e6a58309380b2fa2a3572a535fd63202157a1210"
COLUMNS = ["path", "label", "source", "clean", "damaged", "error"]

parser = argparse.ArgumentParser()
parser.add_argument("--split", required=True)
parser.add_argument("--per-source", type=int, help="only this many clips of each source, to try")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--device", default="cuda")
parser.add_argument("--out", required=True, help="CSV of scores; run again to continue it")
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
out = Path(args.out)
done = {r["path"] for r in read_manifest(out)} if out.exists() else set()
rows = [r for r in rows if r["path"] not in done]


def read_both(row):
    """CaDet's 8 frames of the clip and of its WhatsApp copy, or the reason it failed."""
    with tempfile.TemporaryDirectory() as folder:
        try:
            clean = fetch_clip(row["path"], folder, config)
            damaged = Path(folder) / "damaged.mp4"
            damage_video(clean, damaged)
            return {
                copy: clip_frames(str(p))[FRAME_IDX]
                for copy, p in [("clean", clean), ("damaged", damaged)]
            }
        except subprocess.CalledProcessError:
            return "ffmpeg could not read the video"
        except (OSError, ValueError, RuntimeError) as e:
            return str(e)[:200]


# seed0 of the three released seeds, the one the authors' own example uses
weights = snapshot_download(CADET_REPO, revision=CADET_REVISION, allow_patterns="seed0/*")
detector = CaDet(f"{weights}/seed0", device=args.device)
results, start = Counter(), time.perf_counter()
with open(out, "a", encoding="utf-8", newline="") as f, ThreadPoolExecutor(args.workers) as pool:
    writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
    if not done:
        writer.writeheader()
    # a few dozen clips at a time, so decoded frames never pile up in memory
    for first in range(0, len(rows), 32):
        chunk = rows[first : first + 32]
        for row, frames in zip(chunk, pool.map(read_both, chunk), strict=True):
            line = {k: row[k] for k in ("path", "label", "source")}
            if isinstance(frames, str):
                line["error"] = frames
            else:
                line |= {
                    copy: detector.score_frames(found)["score"] for copy, found in frames.items()
                }
            writer.writerow(line)
            results[row["source"], "error" if isinstance(frames, str) else "ok"] += 1
        f.flush()
        rate = (time.perf_counter() - start) / (first + len(chunk))
        print(f"{first + len(chunk)}/{len(rows)} clips, {rate:.2f} s per clip", flush=True)
for (source, result), count in sorted(results.items()):
    print(f"{source}: {result}: {count}")
