"""Fit E2's calibration and cut-offs on the probe's VAL scores, clean and damaged together."""

import json

import numpy as np
from sklearn.model_selection import GroupKFold

from deepfake_detector.ai_image import score_probe
from deepfake_detector.calibration import (
    apply_platt,
    calibration_error,
    fit_calibration,
    give_verdict,
)
from deepfake_detector.data import read_manifest

FALSE_ALARMS = 0.025
OUT = "results/ai_image_calibration.json"

rows = {r["path"]: r for r in read_manifest("manifests/openfake.csv")}
val = np.load("data/openfake_val.npz")
probe = np.load("data/ai_image_probe.npz")
images = [rows[path] for path in val["path"]]

# uploads can be originals or forwarded copies, so the fit sees both versions of every image
logits = np.concatenate([score_probe(probe, val["clean"]), score_probe(probe, val["damaged"])])
scores = 1 / (1 + np.exp(-logits))
is_fake = np.array([r["label"] == "fake" for r in images] * 2)
groups = np.array([r["group"] for r in images] * 2)
version = np.repeat(["clean", "damaged"], len(images))

# the numbers below come from fits that never saw the image being judged
probs, verdicts = np.zeros(len(scores)), np.empty(len(scores), dtype=object)
for train, held_out in GroupKFold(5).split(scores, groups=groups):
    fold = fit_calibration(scores[train], is_fake[train], FALSE_ALARMS)
    probs[held_out] = apply_platt(fold, scores[held_out])
    verdicts[held_out] = [give_verdict(fold, p) for p in probs[held_out]]

for name in ("clean", "damaged"):
    use = version == name
    before = calibration_error(scores[use], is_fake[use])
    after = calibration_error(probs[use], is_fake[use])
    print(f"{name}: calibration error {100 * before:.1f} % before, {100 * after:.1f} % after")
    for label, fake in [("real", False), ("fake", True)]:
        mine = verdicts[use & (is_fake == fake)]
        shares = [
            f"{v} {100 * np.mean(mine == v):.1f} %"
            for v in ("manipulated", "unsure", "nothing found")
        ]
        print(f"  {label}:", ", ".join(shares))

fitted = fit_calibration(scores, is_fake, FALSE_ALARMS)
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(fitted, f, indent=2)
    f.write("\n")
print(f"saved {OUT}:", json.dumps(fitted))
