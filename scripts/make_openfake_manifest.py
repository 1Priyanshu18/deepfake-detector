"""Freeze the OpenFake TRAIN / VAL / TEST lists from its label columns, without its images."""

from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from deepfake_detector.data import COLUMNS, build_openfake, write_manifest
from deepfake_detector.utils import load_config

WANTED = ["label", "model", "type", "row_id", "image_sha256", "prompt"]

config = load_config("configs/openfake.yaml")


def read_labels(file):
    saved = Path(config["labels"]) / file
    if not saved.exists():
        saved.parent.mkdir(parents=True, exist_ok=True)
        remote = f"datasets/{config['repo']}@{config['revision']}/{file}"
        with HfFileSystem().open(remote, block_size=2**18) as f:
            pq.write_table(pq.ParquetFile(f).read(columns=WANTED), saved)
        print("fetched labels of", file)
    return [{**row, "file": file} for row in pq.read_table(saved, columns=WANTED).to_pylist()]


labels, per_label = {}, {}
for split, wanted in config["splits"].items():
    rows = [row for file in wanted["files"] for row in read_labels(file)]
    labels[split] = [
        row
        for row in rows
        if row["model"] not in config["leave_out"]
        and row["type"] == wanted.get("only_type", row["type"])
    ]
    per_label[split] = wanted["per_label"]

rows = build_openfake(labels, per_label, config["seed"])
write_manifest(config["manifest"], rows, [*COLUMNS, "source"])
for (split, label), count in Counter((r["split"], r["label"]) for r in rows).items():
    sources = Counter(r["source"] for r in rows if (r["split"], r["label"]) == (split, label))
    most, least = sources.most_common()[0], sources.most_common()[-1]
    print(f"{split} {label}: {count} from {len(sources)} sources, {most} to {least}")
