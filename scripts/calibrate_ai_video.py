"""Fit E5's calibration on the LoRA model's VAL scores; cut-offs come from the clean real clips."""

import csv
import json

import numpy as np
from sklearn.model_selection import GroupKFold

from deepfake_detector.calibration import (
    apply_platt,
    calibration_error,
    fit_platt,
    give_verdict,
    pick_cutoff,
)
from deepfake_detector.data import read_manifest

FALSE_ALARMS = 0.017
OUT = "results/ai_video_calibration.json"

groups_by_path = {r["path"]: r["group"] for r in read_manifest("manifests/ai_video.csv")}
with open("data/ai_video_lora/val_scores.csv", encoding="utf-8") as f:
    clips = list(csv.DictReader(f))

# uploads can be originals or forwarded copies, so the fit sees both versions of every clip
logits = np.array([float(c["clean"]) for c in clips] + [float(c["damaged"]) for c in clips])
scores = 1 / (1 + np.exp(-logits))
is_fake = np.array([c["label"] == "fake" for c in clips] * 2)
groups = np.array([groups_by_path[c["path"]] for c in clips] * 2)
version = np.repeat(["clean", "damaged"], len(clips))


def fit_on_clean_reals(use):
    # originals look a little faker to a model trained on compressed copies, so they set cut-offs
    platt = fit_platt(scores[use], is_fake[use])
    real_probs = apply_platt(platt, scores[use & ~is_fake & (version == "clean")])
    return platt | {
        "unsure_above": pick_cutoff(real_probs, 0.10),
        "fake_above": pick_cutoff(real_probs, FALSE_ALARMS),
    }


# the numbers below come from fits that never saw the clip being judged
probs, verdicts = np.zeros(len(scores)), np.empty(len(scores), dtype=object)
for train, held_out in GroupKFold(5).split(scores, groups=groups):
    use = np.zeros(len(scores), dtype=bool)
    use[train] = True
    fold = fit_on_clean_reals(use)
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

fitted = fit_on_clean_reals(np.ones(len(scores), dtype=bool))
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(fitted, f, indent=2)
    f.write("\n")
print(f"saved {OUT}:", json.dumps(fitted))
