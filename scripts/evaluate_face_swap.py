"""Results of E1 on one file of saved scores, with the calibration and cut-offs fitted on VAL."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from deepfake_detector.calibration import apply_platt, calibration_error, give_verdict
from deepfake_detector.data import read_face_scores, read_manifest
from deepfake_detector.face_swap import combine_people

VERDICTS = ["manipulated", "unsure", "nothing found"]

parser = argparse.ArgumentParser()
parser.add_argument("scores")
parser.add_argument("--manifest", default="manifests/dfdc.csv")
parser.add_argument(
    "--by-folder", action="store_true", help="each folder of fakes against all reals (DF26's tools)"
)
args = parser.parse_args()

videos = read_face_scores(args.scores)
calibration = json.loads(Path("results/face_swap_calibration.json").read_text())["video"]
group_of = {r["path"]: r["group"] for r in read_manifest(args.manifest)}

is_fake = np.array([v["label"] == "fake" for v in videos.values()])
groups = np.array([group_of[path] for path in videos])
raw = []
for video in videos.values():
    people = video["people"].values()
    raw.append(combine_people([p["face_size"] for p in people], [p["scores"] for p in people]))
scored = np.array([s is not None for s in raw])
probs = apply_platt(calibration, np.array([s for s in raw if s is not None]))
fake = is_fake[scored]

# resample whole real/fake groups, since a fake and its original are not independent
rng = np.random.default_rng(0)
members = [np.flatnonzero(groups[scored] == g) for g in np.unique(groups[scored])]
resampled = []
for _ in range(1000):
    rows = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
    resampled.append(roc_auc_score(fake[rows], probs[rows]))

verdicts = np.full(len(videos), "unsure", dtype=object)
verdicts[scored] = [give_verdict(calibration, p) for p in probs]
results = {
    "videos": len(videos),
    "without_usable_face": int((~scored).sum()),
    "auroc": roc_auc_score(fake, probs),
    "auroc_95": list(np.quantile(resampled, [0.025, 0.975])),
    "calibration_error": calibration_error(probs, fake),
    "real": {v: float(np.mean(verdicts[~is_fake] == v)) for v in VERDICTS},
    "fake": {v: float(np.mean(verdicts[is_fake] == v)) for v in VERDICTS},
}
if args.by_folder:
    # DF26 is 90 % fake and the calibration assumes half, so its error would mean nothing
    del results["calibration_error"]
    folders = np.array([Path(path).parent.name for path in videos])
    caught = verdicts == "manipulated"
    results["by_folder"] = {}
    for folder in np.unique(folders[is_fake]):
        mine = is_fake & (folders == folder)
        keep = (mine | ~is_fake)[scored]
        results["by_folder"][str(folder)] = {
            "videos": int(mine.sum()),
            "auroc": roc_auc_score(fake[keep], probs[keep]),
            "manipulated": float(caught[mine].mean()),
        }
out = Path(args.scores).with_suffix(".json")
out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")

low, high = results["auroc_95"]
print(f"{len(videos)} videos, {results['without_usable_face']} without a usable face")
print(f"AUROC {100 * results['auroc']:.1f} % (95 % range {100 * low:.1f} to {100 * high:.1f})")
if not args.by_folder:
    print(f"calibration error {100 * results['calibration_error']:.1f} %")
for label in ("real", "fake"):
    print(f"{label}:", ", ".join(f"{v} {100 * s:.1f} %" for v, s in results[label].items()))
for folder, r in results.get("by_folder", {}).items():
    caught_share = f"{100 * r['manipulated']:.1f} % called manipulated"
    print(f"  {folder}: {r['videos']} videos, AUROC {100 * r['auroc']:.1f} %, {caught_share}")
print(f"saved {out}")
