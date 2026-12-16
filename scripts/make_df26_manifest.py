"""List DF26 in our manifest format. DF26 may not be shared, so the list is never committed."""

import argparse
import csv
from pathlib import Path

from deepfake_detector.data import write_manifest

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True, help="folder with DF26's metadata/videos.csv")
parser.add_argument("--out", required=True)
args = parser.parse_args()

with open(Path(args.root) / "metadata/videos.csv", encoding="utf-8", newline="") as f:
    # clip_id ties a real clip to the fakes made from it
    rows = [
        {"path": r["video_path"], "label": r["label"], "group": r["clip_id"], "split": "TEST"}
        for r in csv.DictReader(f)
    ]
write_manifest(args.out, rows)
print(f"{args.out}: {len(rows)} videos, {sum(r['label'] == 'real' for r in rows)} real")
