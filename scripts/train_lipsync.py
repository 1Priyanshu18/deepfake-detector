"""Train the lip-sync model on the prepared clips and keep the epoch that does best on VAL.

Best means the highest mean of two AUROCs: tools seen in training, and tools that are only in VAL.
Both count the clean and the damaged copies.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from deepfake_detector.data import read_manifest
from deepfake_detector.lip_sync import (
    MOUTH_FRAMES,
    WINDOW,
    LipSyncNet,
    mouth_tensor,
    score_windows,
)
from deepfake_detector.utils import load_config, set_seed

KINDS = ("clean", "damaged")

parser = argparse.ArgumentParser()
parser.add_argument(
    "--clips", required=True, help="folder with train/ and val/ from prepare_lipsync"
)
parser.add_argument("--lr", type=float, help="instead of the one in the config")
parser.add_argument("--epochs", type=int, help="instead of the one in the config")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--out", required=True, help="folder for the model, its config and VAL scores")
args = parser.parse_args()

config = load_config("configs/lipsync_train.yaml")
config["lr"] = args.lr or config["lr"]
config["epochs"] = args.epochs or config["epochs"]
split_config = load_config("configs/lipsync.yaml")
set_seed(config["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_clips(split):
    clips = []
    for row in read_manifest(split_config["manifest"]):
        path = Path(args.clips) / split.lower() / Path(row["path"]).with_suffix(".npz")
        if row["split"] == split and path.exists():
            with np.load(path) as arrays:
                clips.append(row | {"arrays": dict(arrays)})
    return clips


def read_mouths(arrays, kind, frames=None):
    sizes = arrays[f"{kind}_sizes"]
    ends = np.cumsum(sizes)
    jpegs = arrays[f"{kind}_mouths"]
    frames = range(len(sizes)) if frames is None else frames
    return np.stack([cv2.imdecode(jpegs[ends[i] - sizes[i] : ends[i]], 1) for i in frames])


def change_movement(points, rng):
    """Make all movement up to twice as large or small, so a calm head alone is a weaker clue."""
    middle = points.mean(0)
    return middle + (points - middle) * 2 ** rng.uniform(-1, 1)


def change_look(mouths, rng):
    """Blur or sharpen, brightness and contrast, the same for the whole window, so they are no clue.

    Most tools in TRAIN leave the mouth softer than real, but newer ones leave it sharper.
    """
    mouths = mouths.astype(np.float32)
    look = rng.choice(["as it is", "blurred", "sharpened"])
    if look != "as it is":
        sigma = rng.uniform(0.3, 2.5) if look == "blurred" else 1
        soft = np.stack([cv2.GaussianBlur(m, (0, 0), sigma) for m in mouths])
        mouths = soft if look == "blurred" else mouths + rng.uniform(0.5, 2.5) * (mouths - soft)
    contrast, brightness = rng.uniform(0.8, 1.2), rng.uniform(-25, 25)
    return np.clip(mouths * contrast + brightness, 0, 255).astype(np.uint8)


class Windows(Dataset):
    def __init__(self, clips):
        self.clips = clips

    def __len__(self):
        return len(self.clips) * config["windows_per_clip"]

    def __getitem__(self, i):
        clip = self.clips[i % len(self.clips)]
        rng = np.random.default_rng(torch.randint(2**31, (1,)).item())
        kind = rng.choice([k for k in KINDS if f"{k}_sizes" in clip["arrays"]])
        start = rng.integers(len(clip["arrays"][f"{kind}_sizes"]) - WINDOW + 1)
        mouths = read_mouths(clip["arrays"], kind, start + MOUTH_FRAMES)
        points = clip["arrays"][f"{kind}_points"][start : start + WINDOW].astype(np.float32)
        points = torch.from_numpy(change_movement(points, rng)).float()
        return mouth_tensor(change_look(mouths, rng)), points, int(clip["label"] == "fake")


def score_val(model, clips):
    model.eval()
    for clip in clips:
        for kind in KINDS:
            if f"{kind}_sizes" in clip["arrays"]:
                points = clip["arrays"][f"{kind}_points"]
                scores = score_windows(model, read_mouths(clip["arrays"], kind), points)
                clip[kind] = float(scores.mean())


def auroc(clips, tools, kinds=KINDS):
    picked = [c for c in clips if c["label"] == "real" or c["source"] in tools]
    pairs = [(c["label"] == "fake", c[kind]) for c in picked for kind in kinds if kind in c]
    labels, scores = zip(*pairs, strict=True)
    return round(100 * roc_auc_score(labels, scores), 2)


train, val = load_clips("TRAIN"), load_clips("VAL")
print(f"{len(train)} TRAIN clips, {len(val)} VAL clips", flush=True)
unseen = set(split_config["val_only_tools"])
seen = {c["source"] for c in val if c["label"] == "fake"} - unseen

model = LipSyncNet(pretrained=True).to(device)
optimizer = torch.optim.Adam(
    model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
)
loader = DataLoader(
    Windows(train), config["batch_size"], shuffle=True, num_workers=args.workers, drop_last=True
)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
history, best = [], 0
for epoch in range(1, config["epochs"] + 1):
    start = time.perf_counter()
    model.train()
    losses = []
    for mouths, points, labels in loader:
        labels = labels.to(device)
        verdicts = model(mouths.to(device), points.to(device))
        loss = sum(torch.nn.functional.cross_entropy(v, labels) for v in verdicts)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    score_val(model, val)
    row = {"epoch": epoch, "loss": round(float(np.mean(losses)), 4)}
    row |= {"seen_tools": auroc(val, seen), "unseen_tools": auroc(val, unseen)}
    history.append(row)
    print(row, f"{time.perf_counter() - start:.0f} s", flush=True)
    if row["seen_tools"] + row["unseen_tools"] > best:
        best = row["seen_tools"] + row["unseen_tools"]
        torch.save(model.state_dict(), out / "lip_sync.pt")
        by_tool = {
            kind: {tool: auroc(val, {tool}, [kind]) for tool in sorted(seen | unseen)}
            for kind in KINDS
        }
        with open(out / "val_scores.csv", "w", encoding="utf-8", newline="") as f:
            columns = ["path", "label", "source", *KINDS]
            writer = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(val)
        summary = {"config": config, "best_epoch": epoch, "auroc_by_tool": by_tool}
    (out / "summary.json").write_text(json.dumps(summary | {"history": history}, indent=2))
