"""Train E5's linear probe on TRAIN's damaged frames and choose its setting on VAL."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from deepfake_detector.data import read_manifest

OUT = "results/ai_video_val.json"

rows = {r["path"]: r for r in read_manifest("manifests/ai_video.csv")}


def load_numbers(split):
    numbers = dict(np.load(f"data/ai_video_{split}.npz"))
    return numbers, np.array([rows[p]["label"] == "fake" for p in numbers["path"]])


train, train_fake = load_numbers("train")
val, val_fake = load_numbers("val")
# every frame is a training example; TRAIN uses only damaged copies, so quality is no clue
frames = train["damaged"].reshape(-1, train["damaged"].shape[-1]).astype(np.float32)
frame_fake = np.repeat(train_fake, train["damaged"].shape[1])
mean, std = frames.mean(axis=0), frames.std(axis=0)

results, best = {}, None
for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
    model = LogisticRegression(alpha=alpha, max_iter=2000).fit((frames - mean) / std, frame_fake)
    weights = model.coef_[0] / std
    bias = model.intercept_[0] - mean @ weights
    aurocs = {}
    for copy in ("clean", "damaged"):
        scores = (val[copy].astype(np.float32) @ weights + bias).mean(axis=1)
        aurocs[copy] = roc_auc_score(val_fake, scores)
    shown = ", ".join(f"{copy} {100 * a:.1f} %" for copy, a in aurocs.items())
    print(f"alpha {alpha:g}: VAL AUROC {shown}")
    results[f"{alpha:g}"] = aurocs
    if best is None or np.mean(list(aurocs.values())) > np.mean(list(best[2].values())):
        best = (alpha, (weights, bias), aurocs)

alpha, (weights, bias), aurocs = best
np.savez("data/ai_video_probe.npz", weights=weights, bias=bias)
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump({"probe": {"alpha": alpha, "auroc": aurocs, "all": results}}, f, indent=2)
    f.write("\n")
print(f"alpha {alpha:g} chosen, saved {OUT}")
