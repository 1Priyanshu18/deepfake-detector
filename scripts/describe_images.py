"""Save PE-Core-L's numbers for every image of one OpenFake split, and DDA's scores outside TRAIN.

Downloads one part of OpenFake at a time and deletes it after use.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

from deepfake_detector.ai_image import (
    cut_crops,
    cut_varied_crop,
    describe_crops,
    load_backbone,
    load_dda,
    score_dda,
)
from deepfake_detector.damage import damage_image
from deepfake_detector.data import read_manifest
from deepfake_detector.utils import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", default="manifests/openfake.csv")
parser.add_argument("--split", required=True, choices=["TRAIN", "VAL", "TEST", "TEST_REDDIT"])
parser.add_argument("--parts", required=True, help="folder for the downloaded parts")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--out", required=True)
args = parser.parse_args()

config = load_config("configs/openfake.yaml")
wanted = {}
for row in read_manifest(args.manifest):
    if row["split"] == args.split:
        file, row_id = row["path"].rsplit("/", 1)
        wanted.setdefault(file, set()).add(row_id)
total = sum(len(ids) for ids in wanted.values())

device = "cuda" if torch.cuda.is_available() else "cpu"
backbone = load_backbone(device)
dda = load_dda(device) if args.split != "TRAIN" else None


def cut(row):
    image = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    if args.split == "TRAIN":
        # seeded by the image itself, so the order of the threads does not matter
        seed = int(row["row_id"].removeprefix("openfake-"), 16)
        return {"varied": cut_varied_crop(image, np.random.default_rng(seed))}
    return {"clean": cut_crops(image), "damaged": cut_crops(damage_image(image))}


results = {"path": []}
start = time.perf_counter()
with ThreadPoolExecutor(args.workers) as pool:
    for file, row_ids in wanted.items():
        part = Path(args.parts) / file
        if not part.exists():
            hf_hub_download(
                config["repo"],
                file,
                repo_type="dataset",
                revision=config["revision"],
                local_dir=args.parts,
            )
        with pq.ParquetFile(part) as parquet:
            for batch in parquet.iter_batches(batch_size=32, columns=["image.bytes", "row_id"]):
                rows = [row for row in batch.to_pylist() if row["row_id"] in row_ids]
                for row, versions in zip(rows, pool.map(cut, rows), strict=True):
                    if versions is None:
                        print("cannot read", row["row_id"])
                        continue
                    results["path"].append(f"{file}/{row['row_id']}")
                    for name, crops in versions.items():
                        numbers = describe_crops(backbone, crops).astype(np.float16)
                        results.setdefault(name, []).append(numbers)
                        if dda:
                            results.setdefault(f"{name}_dda", []).append(score_dda(dda, crops))
        part.unlink()
        done = len(results["path"])
        minutes = (time.perf_counter() - start) / 60
        print(f"{done}/{total} images, {minutes:.1f} minutes", flush=True)

np.savez(args.out, **{name: np.array(values) for name, values in results.items()})
print(f"saved {args.out}, {total - len(results['path'])} images missing")
