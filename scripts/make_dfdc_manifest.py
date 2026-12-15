"""Freeze the DFDC VAL / TEST split from the metadata.json label files of parts 00-09."""

import json
from collections import Counter
from pathlib import Path

from deepfake_detector.data import build_dfdc, write_manifest
from deepfake_detector.utils import load_config

config = load_config("configs/dfdc.yaml")
labels = {}
for part in sorted(p for parts in config["parts"].values() for p in parts):
    file = Path(config["labels"]) / f"part_{part:02d}" / "metadata.json"
    labels[part] = json.loads(file.read_text(encoding="utf-8"))

rows = build_dfdc(labels, config["parts"], config["seed"])
Path(config["manifest"]).parent.mkdir(exist_ok=True)
write_manifest(config["manifest"], rows)
for (split, label), count in sorted(Counter((r["split"], r["label"]) for r in rows).items()):
    print(split, label, count)
