"""Fit E3's calibration and cut-off on VAL, clean and damaged copies together."""

import csv
import json

import numpy as np
from sklearn.model_selection import GroupKFold

from deepfake_detector.calibration import (
    apply_platt,
    calibration_error,
    fit_calibration,
    give_verdict,
)
from deepfake_detector.data import read_manifest

FALSE_ALARMS = 0.017
OUT = "results/lip_sync_calibration.json"

copies = list(csv.DictReader(open("results/lip_sync_val.csv", encoding="utf-8")))
group_of = {r["path"]: r["group"] for r in read_manifest("manifests/lipsync.csv")}
# the higher of the two, as in clip_score
scores = np.array([max(float(c["mouth"]), float(c["movement"])) for c in copies])
is_fake = np.array([c["label"] == "fake" for c in copies])
groups = np.array([group_of[c["path"]] for c in copies])
sources = np.array([c["source"] for c in copies])
damaged = np.array([c["copy"] == "damaged" for c in copies])

# the numbers below come from fits that never saw the clip being judged
probs, verdicts = np.zeros(len(scores)), np.empty(len(scores), dtype=object)
for train, held_out in GroupKFold(5).split(scores, groups=groups):
    fold = fit_calibration(scores[train], is_fake[train], FALSE_ALARMS)
    probs[held_out] = apply_platt(fold, scores[held_out])
    verdicts[held_out] = [give_verdict(fold, p) for p in probs[held_out]]

print(f"calibration error {100 * calibration_error(scores, is_fake):.1f} % before,", end=" ")
print(f"{100 * calibration_error(probs, is_fake):.1f} % after")
names = ["real"] + sorted(set(sources[is_fake]))
for name in names:
    for copy, use in [("clean", ~damaged), ("damaged", damaged)]:
        mine = use & (~is_fake if name == "real" else is_fake & (sources == name))
        shares = [
            f"{v} {100 * np.mean(verdicts[mine] == v):.1f} %"
            for v in ("manipulated", "unsure", "nothing found")
        ]
        print(f"{name:12} {copy:8}", ", ".join(shares))

fitted = fit_calibration(scores, is_fake, FALSE_ALARMS)
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(fitted, f, indent=2)
    f.write("\n")
print(f"saved {OUT}:", json.dumps(fitted))
