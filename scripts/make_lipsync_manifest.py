"""Freeze the LipSync-A TRAIN / VAL / TEST lists, keeping clips of the same scene in one split."""

import argparse
from collections import Counter

import numpy as np

from deepfake_detector.data import COLUMNS, build_lipsync, list_lipsync, write_manifest
from deepfake_detector.utils import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--out", help="write somewhere else, to look before freezing")
args = parser.parse_args()

config = load_config("configs/lipsync.yaml")
clips = list_lipsync(config["repo"], config["revision"], config["leave_out"])
scenes = np.load(config["scenes"])
row_of = {content: i for i, content in enumerate(scenes["contents"].tolist())}
numbers = scenes["numbers"].astype(np.float32)
numbers = numbers[[row_of[clip["made_from"][0]] for clip in clips]]
numbers /= np.linalg.norm(numbers, axis=1, keepdims=True)
contents = [clip["made_from"][0] for clip in clips]
for clip, own in zip(clips, numbers, strict=True):
    alike = np.flatnonzero(numbers @ own > config["same_scene"])
    clip["made_from"] += [contents[i] for i in alike]

rows = build_lipsync(
    clips, config["test_tools"], config["val_only_tools"], config["val_share"], config["seed"]
)
write_manifest(args.out or config["manifest"], rows, [*COLUMNS, "source"])
for split in ("TRAIN", "VAL", "TEST"):
    for label in ("real", "fake"):
        sources = Counter(r["source"] for r in rows if (r["split"], r["label"]) == (split, label))
        print(f"{split} {label}: {sources.total()} clips, {dict(sources.most_common())}")
