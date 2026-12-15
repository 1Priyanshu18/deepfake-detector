"""Fit E1's calibration and cut-offs on VAL, for videos and for photos."""

import json
from collections import Counter

import numpy as np
from sklearn.model_selection import GroupKFold

from deepfake_detector.calibration import (
    apply_platt,
    calibration_error,
    fit_calibration,
    give_verdict,
    reliability,
)
from deepfake_detector.data import read_face_scores, read_manifest
from deepfake_detector.face_swap import combine_people

FALSE_ALARMS = {"video": 0.017, "image": 0.025}
OUT = "results/face_swap_calibration.json"


def middle_frame(video):
    """The people in a video's middle frame, as if that frame were a photo."""
    times = sorted({t for p in video["people"].values() for t in p["times"]})
    middle = times[len(times) // 2]
    return [
        (p["face_size"], [p["scores"][p["times"].index(middle)]])
        for p in video["people"].values()
        if middle in p["times"]
    ]


videos = read_face_scores("results/face_swap_dfdc_val_8.csv")
group_of = {r["path"]: r["group"] for r in read_manifest("manifests/dfdc.csv")}
is_fake = np.array([v["label"] == "fake" for v in videos.values()])
groups = np.array([group_of[path] for path in videos])

fitted = {}
for kind, false_alarms in FALSE_ALARMS.items():
    raw = []
    for video in videos.values():
        people = [(p["face_size"], p["scores"]) for p in video["people"].values()]
        if kind == "image":
            people = middle_frame(video)
        sizes, scores = zip(*people, strict=True)
        raw.append(combine_people(sizes, scores, **({"min_frames": 1} if kind == "image" else {})))
    usable = np.array([s is not None for s in raw])
    scores = np.array([s for s in raw if s is not None])
    fake = is_fake[usable]
    fitted[kind] = fit_calibration(scores, fake, false_alarms)

    # the numbers below come from fits that never saw the video being judged
    probs, verdicts = np.zeros(len(scores)), np.empty(len(scores), dtype=object)
    for train, held_out in GroupKFold(5).split(scores, groups=groups[usable]):
        fold = fit_calibration(scores[train], fake[train], false_alarms)
        probs[held_out] = apply_platt(fold, scores[held_out])
        verdicts[held_out] = [give_verdict(fold, p) for p in probs[held_out]]

    print(f"\n{kind}: {len(scores)} scored, {(~usable).sum()} unsure for lack of a usable face")
    before, after = calibration_error(scores, fake), calibration_error(probs, fake)
    print(f"calibration error {100 * before:.1f} % before, {100 * after:.1f} % after")
    for count, predicted, actual in reliability(probs, fake):
        print(f"  says {100 * predicted:3.0f} % fake, really {100 * actual:3.0f} %  ({count})")
    for name, label in [("real", False), ("fake", True)]:
        counts = Counter(verdicts[fake == label])
        counts["unsure"] += int((~usable & (is_fake == label)).sum())
        total = sum(counts.values())
        print(f"  {name}:", ", ".join(f"{v} {100 * n / total:.1f} %" for v, n in counts.items()))

with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(fitted, f, indent=2)
    f.write("\n")
print(f"\nsaved {OUT}:", json.dumps(fitted))
