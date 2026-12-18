"""Fine-tune PE-Core-L with LoRA on TRAIN's damaged frames and keep the best epoch on VAL.

Best means the highest mean of the clean and damaged VAL AUROCs, the same rule as the probe.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from deepfake_detector.ai_image import PE_NORM
from deepfake_detector.ai_video import AIVideoNet, read_crops, score_clips
from deepfake_detector.data import read_manifest
from deepfake_detector.utils import load_config, set_seed

parser = argparse.ArgumentParser()
parser.add_argument(
    "--clips", required=True, help="folder with train/ and val/ from prepare_ai_video"
)
parser.add_argument("--limit", type=int, help="only this many clips of each split, for a short run")
parser.add_argument("--epochs", type=int, help="instead of the one in the config")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--out", required=True)
args = parser.parse_args()

config = load_config("configs/ai_video_train.yaml")
config["epochs"] = args.epochs or config["epochs"]
set_seed(config["seed"])
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_clips(split):
    clips = []
    for row in read_manifest("manifests/ai_video.csv"):
        path = Path(args.clips) / split.lower() / (row["path"].replace(".zip/", "/") + ".npz")
        if row["split"] == split and path.exists():
            with np.load(path) as arrays:
                clips.append(row | {"arrays": dict(arrays)})
    return clips[: args.limit] if args.limit else clips


class Frames(Dataset):
    def __init__(self, clips):
        self.clips = clips

    def __len__(self):
        return len(self.clips) * config["frames_per_clip"]

    def __getitem__(self, i):
        clip = self.clips[i % len(self.clips)]
        rng = np.random.default_rng(torch.randint(2**31, (1,)).item())
        crops = read_crops(clip["arrays"], "damaged")
        crop = crops[rng.integers(len(crops))]
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
        rgb = torch.from_numpy(np.ascontiguousarray(crop[..., ::-1])).permute(2, 0, 1).float() / 255
        mean, std = (torch.tensor(v).view(3, 1, 1) for v in PE_NORM)
        return (rgb - mean) / std, float(clip["label"] == "fake")


def score_val(model, clips):
    model.eval()
    for copy in ("clean", "damaged"):
        crops = [read_crops(c["arrays"], copy) for c in clips]
        for clip, score in zip(clips, score_clips(model, crops), strict=True):
            clip[copy] = float(score)
    is_fake = [c["label"] == "fake" for c in clips]
    return {copy: roc_auc_score(is_fake, [c[copy] for c in clips]) for copy in ("clean", "damaged")}


train, val = load_clips("TRAIN"), load_clips("VAL")
print(f"{len(train)} TRAIN clips, {len(val)} VAL clips", flush=True)
model = AIVideoNet(config["rank"]).to(device)
model.backbone.set_grad_checkpointing(True)
lora = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head.")]
optimizer = torch.optim.AdamW(
    [
        {"params": lora, "lr": config["lr"]},
        {"params": model.head.parameters(), "lr": config["head_lr"]},
    ],
    weight_decay=config["weight_decay"],
)
scaler = torch.amp.GradScaler(enabled=device == "cuda")
loader = DataLoader(
    Frames(train), config["batch_size"], shuffle=True, num_workers=args.workers, drop_last=True
)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
history, best = [], 0
for epoch in range(1, config["epochs"] + 1):
    start = time.perf_counter()
    model.train()
    losses = []
    for images, labels in loader:
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(images.to(device))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits.float(), labels.to(device).float()
        )
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    aurocs = score_val(model, val)
    row = {"epoch": epoch, "loss": round(float(np.mean(losses)), 4)}
    row |= {copy: round(100 * a, 2) for copy, a in aurocs.items()}
    history.append(row)
    print(row, f"{time.perf_counter() - start:.0f} s", flush=True)
    if np.mean(list(aurocs.values())) > best:
        best = np.mean(list(aurocs.values()))
        torch.save(model.trained_part(), out / "lora.pt")
        with open(out / "val_scores.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                ["path", "label", "source", "clean", "damaged"],
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(val)
        summary = {"config": config, "best_epoch": epoch}
    (out / "summary.json").write_text(json.dumps(summary | {"history": history}, indent=2))
