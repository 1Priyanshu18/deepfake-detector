"""Results of DDA and the probe on one test set, with every cut-off taken from VAL."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from deepfake_detector.calibration import (
    apply_platt,
    calibration_error,
    give_verdict,
    pick_cutoff,
)
from deepfake_detector.data import read_manifest

VERSIONS = ["clean", "damaged"]
VERDICTS = ["manipulated", "unsure", "nothing found"]
FALSE_ALARMS = 0.025

parser = argparse.ArgumentParser()
parser.add_argument("numbers", help=".npz file from describe_images.py")
parser.add_argument("--manifest", default="manifests/openfake.csv")
parser.add_argument("--out", required=True)
args = parser.parse_args()

probe = np.load("data/ai_image_probe.npz")
calibration = json.loads(Path("results/ai_image_calibration.json").read_text())


def load_labels(numbers, manifest):
    rows = {r["path"]: r for r in read_manifest(manifest)}
    return [rows[path] for path in numbers["path"]]


def score(numbers):
    """Each detector's score per image, averaged over its 5 crops."""
    return {
        "dda": {v: numbers[f"{v}_dda"].mean(axis=1) for v in VERSIONS},
        "probe": {
            v: (numbers[v].astype(np.float32) @ probe["weights"] + probe["bias"]).mean(axis=1)
            for v in VERSIONS
        },
    }


val = np.load("data/openfake_val.npz")
val_real = np.array([r["label"] == "real" for r in load_labels(val, "manifests/openfake.csv")])
val_scores = score(val)

test = np.load(args.numbers)
images = load_labels(test, args.manifest)
is_fake = np.array([r["label"] == "fake" for r in images])
sources = np.array([r["source"] for r in images])
# copies of one image or prompt are resampled together
members = {}
for i, row in enumerate(images):
    members.setdefault(row["group"], []).append(i)
members = [np.array(m) for m in members.values()]


def auroc_range(scores):
    rng = np.random.default_rng(0)
    values = []
    for _ in range(1000):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        values.append(roc_auc_score(is_fake[rows], scores[rows]))
    return list(np.quantile(values, [0.025, 0.975]))


results = {"images": len(images), "real": int((~is_fake).sum())}
for name, versions in score(test).items():
    real_scores = np.concatenate([val_scores[name][v][val_real] for v in VERSIONS])
    cutoff = pick_cutoff(real_scores, FALSE_ALARMS)
    results[name] = {}
    for version, scores in versions.items():
        flagged = scores > cutoff
        caught, alarms = float(flagged[is_fake].mean()), float(flagged[~is_fake].mean())
        result = {
            "auroc": roc_auc_score(is_fake, scores),
            "auroc_95": auroc_range(scores),
            "balanced_accuracy": (caught + 1 - alarms) / 2,
            "caught": caught,
            "false_alarms": alarms,
        }
        low, high = result["auroc_95"]
        print(f"{name} {version}: AUROC {100 * result['auroc']:.1f} %", end=" ")
        print(f"({100 * low:.1f} to {100 * high:.1f}), caught {100 * caught:.1f} %", end=", ")
        print(f"false alarms {100 * alarms:.1f} %")

        if name == "dda":
            probs = apply_platt(calibration, 1 / (1 + np.exp(-scores)))
            verdicts = np.array([give_verdict(calibration, p) for p in probs])
            result["calibration_error"] = calibration_error(probs, is_fake)
            for label, use in [("real", ~is_fake), ("fake", is_fake)]:
                result[label] = {v: float(np.mean(verdicts[use] == v)) for v in VERDICTS}
                shares = ", ".join(f"{v} {100 * s:.1f} %" for v, s in result[label].items())
                print(f"  {label}: {shares}")
            print(f"  calibration error {100 * result['calibration_error']:.1f} %")

        result["flagged_by_source"] = {}
        for label, kind in [("real", ~is_fake), ("fake", is_fake)]:
            result["flagged_by_source"][label] = {
                str(s): {
                    "images": int((kind & (sources == s)).sum()),
                    "flagged": float(flagged[kind & (sources == s)].mean()),
                }
                for s in np.unique(sources[kind])
            }
        results[name][version] = result

with open(args.out, "w", encoding="utf-8", newline="\n") as f:
    json.dump(results, f, indent=2)
    f.write("\n")
print(f"saved {args.out}")
