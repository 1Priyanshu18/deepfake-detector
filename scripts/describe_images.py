"""Save PE-Core-L's numbers for every image of one split, and DDA's scores outside TRAIN.

Reads images from a folder, or downloads one part of OpenFake at a time and deletes it after use.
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
parser.add_argument("--parts", help="folder for the downloaded parts of OpenFake")
parser.add_argument("--folder", help="folder that already holds the images, instead of OpenFake")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--out", required=True)
args = parser.parse_args()

rows = [row for row in read_manifest(args.manifest) if row["split"] == args.split]
wanted = {row["path"] for row in rows}


def read_openfake():
    config = load_config("configs/openfake.yaml")
    for file in dict.fromkeys(row["path"].rsplit("/", 1)[0] for row in rows):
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
                images = [(f"{file}/{r['row_id']}", r["image"]["bytes"]) for r in batch.to_pylist()]
                yield [(path, data) for path, data in images if path in wanted]
        part.unlink()


def read_folder():
    for start in range(0, len(rows), 32):
        paths = [row["path"] for row in rows[start : start + 32]]
        yield [(path, (Path(args.folder) / path).read_bytes()) for path in paths]


device = "cuda" if torch.cuda.is_available() else "cpu"
backbone = load_backbone(device)
dda = load_dda(device) if args.split != "TRAIN" else None


def cut(image):
    path, data = image
    pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        return None
    if args.split == "TRAIN":
        # seeded by the image itself, so the order of the threads does not matter
        seed = int(path.rsplit("/openfake-", 1)[1], 16)
        return {"varied": cut_varied_crop(pixels, np.random.default_rng(seed))}
    return {"clean": cut_crops(pixels), "damaged": cut_crops(damage_image(pixels))}


results = {"path": []}
start = time.perf_counter()
reported = 0
with ThreadPoolExecutor(args.workers) as pool:
    for images in read_folder() if args.folder else read_openfake():
        for (path, _), versions in zip(images, pool.map(cut, images), strict=True):
            if versions is None:
                print("cannot read", path)
                continue
            results["path"].append(path)
            for name, crops in versions.items():
                numbers = describe_crops(backbone, crops).astype(np.float16)
                results.setdefault(name, []).append(numbers)
                if dda:
                    results.setdefault(f"{name}_dda", []).append(score_dda(dda, crops))
        done = len(results["path"])
        if done - reported >= 500:
            reported = done
            minutes = (time.perf_counter() - start) / 60
            print(f"{done}/{len(rows)} images, {minutes:.1f} minutes", flush=True)

np.savez(args.out, **{name: np.array(values) for name, values in results.items()})
print(f"saved {args.out}, {len(rows) - len(results['path'])} images missing")
