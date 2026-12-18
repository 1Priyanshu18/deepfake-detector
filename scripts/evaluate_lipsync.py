"""Results of E3 on TEST scores, with the calibration and cut-off fitted on VAL.

A TEST clip without a usable copy counts as "unsure", as the app would answer.
"""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from deepfake_detector.calibration import apply_platt, calibration_error, give_verdict
from deepfake_detector.data import read_manifest

VERDICTS = ["manipulated", "unsure", "nothing found"]
SCORES = "results/lip_sync_test.csv"

calibration = json.loads(Path("results/lip_sync_calibration.json").read_text())
clips = [r for r in read_manifest("manifests/lipsync.csv") if r["split"] == "TEST"]
scored = {
    (c["path"], c["copy"]): max(float(c["mouth"]), float(c["movement"]))
    for c in csv.DictReader(open(SCORES, encoding="utf-8"))
}
results = {}
for copy in ("clean", "damaged"):
    raw = [scored.get((c["path"], copy)) for c in clips]
    usable = np.array([s is not None for s in raw])
    probs = apply_platt(calibration, np.array([s for s in raw if s is not None]))
    is_fake = np.array([c["label"] == "fake" for c in clips])
    groups = np.array([c["group"] for c in clips])[usable]
    sources = np.array([c["source"] for c in clips])
    fake = is_fake[usable]

    # resample whole groups, since a fake and its original are not independent
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    resampled = []
    for _ in range(1000):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        resampled.append(roc_auc_score(fake[rows], probs[rows]))

    verdicts = np.full(len(clips), "unsure", dtype=object)
    verdicts[usable] = [give_verdict(calibration, p) for p in probs]
    result = {
        "clips": len(clips),
        "without_usable_face": int((~usable).sum()),
        "auroc": roc_auc_score(fake, probs),
        "auroc_95": list(np.quantile(resampled, [0.025, 0.975])),
        "calibration_error": calibration_error(probs, fake),
        "real": {v: float(np.mean(verdicts[~is_fake] == v)) for v in VERDICTS},
        "fake": {v: float(np.mean(verdicts[is_fake] == v)) for v in VERDICTS},
        "by_tool": {},
    }
    for tool in sorted(set(sources[is_fake])):
        mine = is_fake & (sources == tool)
        keep = (mine | ~is_fake)[usable]
        result["by_tool"][tool] = {
            "clips": int(mine.sum()),
            "auroc": roc_auc_score(fake[keep], probs[keep]),
            **{v: float(np.mean(verdicts[mine] == v)) for v in VERDICTS},
        }
    results[copy] = result

    low, high = result["auroc_95"]
    print(f"\n{copy}: {len(clips)} clips, {result['without_usable_face']} without a usable face")
    print(f"AUROC {100 * result['auroc']:.1f} % (95 % range {100 * low:.1f} to {100 * high:.1f})")
    print(f"calibration error {100 * result['calibration_error']:.1f} %")
    for label in ("real", "fake"):
        print(f"{label}:", ", ".join(f"{v} {100 * s:.1f} %" for v, s in result[label].items()))
    for tool, r in result["by_tool"].items():
        print(f"  {tool}: {r['clips']} clips, AUROC {100 * r['auroc']:.1f} %,", end=" ")
        print(f"{100 * r['manipulated']:.1f} % called manipulated")

out = Path(SCORES).with_suffix(".json")
out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"saved {out}")
