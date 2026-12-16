"""Train E2's linear probe, choose its setting on VAL and compare it with DDA there."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from deepfake_detector.calibration import pick_cutoff
from deepfake_detector.data import read_manifest

FALSE_ALARMS = 0.025
OUT = "results/ai_image_val.json"

rows = {r["path"]: r for r in read_manifest("manifests/openfake.csv")}


def load_numbers(split):
    numbers = dict(np.load(f"data/openfake_{split}.npz"))
    images = [rows[path] for path in numbers["path"]]
    is_fake = np.array([r["label"] == "fake" for r in images])
    return numbers, is_fake, np.array([r["source"] for r in images])


train, train_fake, train_source = load_numbers("train")
val, val_fake, val_source = load_numbers("val")
train_numbers = train["varied"][:, 0].astype(np.float32)
real_sources = np.unique(val_source[~val_fake])


def fit_probe(alpha, use):
    numbers = train_numbers[use]
    mean, std = numbers.mean(axis=0), numbers.std(axis=0)
    model = LogisticRegression(alpha=alpha, max_iter=2000)
    model.fit((numbers - mean) / std, train_fake[use])
    weights = model.coef_[0] / std
    return weights, model.intercept_[0] - mean @ weights


def score_val(probe):
    weights, bias = probe
    return {
        version: (val[version].astype(np.float32) @ weights + bias).mean(axis=1)
        for version in ("clean", "damaged")
    }


def measure(scores, use):
    result = {}
    for version, s in scores.items():
        cutoff = pick_cutoff(s[use & ~val_fake], FALSE_ALARMS)
        result[version] = {
            "auroc": roc_auc_score(val_fake[use], s[use]),
            "caught": float((s[use & val_fake] > cutoff).mean()),
        }
    return result


def false_alarms_on(source, scores):
    """Share of one source's photos called fake when the cut-off comes from the other photos."""
    result = {}
    for version, s in scores.items():
        cutoff = pick_cutoff(s[~val_fake & (val_source != source)], FALSE_ALARMS)
        result[version] = float((s[val_source == source] > cutoff).mean())
    return result


def show(name, result):
    parts = [
        f"{version} AUROC {100 * r['auroc']:.1f} %, caught {100 * r['caught']:.1f} %"
        for version, r in result.items()
    ]
    print(f"{name}: {'; '.join(parts)}")


everything, all_val = np.ones(len(train_fake), bool), np.ones(len(val_fake), bool)
best, best_auroc = None, 0
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]:
    probe = fit_probe(alpha, everything)
    result = measure(score_val(probe), all_val)
    show(f"probe, alpha {alpha:g}", result)
    auroc = np.mean([r["auroc"] for r in result.values()])
    if auroc > best_auroc:
        best, best_auroc = (alpha, probe, result), auroc
alpha, probe, probe_result = best

dda = {version: val[f"{version}_dda"].mean(axis=1) for version in ("clean", "damaged")}
results = {"alpha": alpha, "probe": probe_result, "dda": measure(dda, all_val), "new_photos": {}}
show("DDA", results["dda"])

# VAL has the same photo sources as TRAIN, so also judge each source with a probe that never saw it
for source in real_sources:
    unseen = score_val(fit_probe(alpha, train_source != source))
    use = val_fake | (val_source == source)
    comparison = {}
    for name, scores in [("probe", unseen), ("dda", dda)]:
        alarms = false_alarms_on(source, scores)
        comparison[name] = measure(scores, use) | {"false_alarms": alarms}
        show(f"{source} left out, {name}", measure(scores, use))
        print("  false alarms:", ", ".join(f"{v} {100 * a:.1f} %" for v, a in alarms.items()))
    results["new_photos"][str(source)] = comparison

np.savez("data/ai_image_probe.npz", weights=probe[0], bias=probe[1])
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(results, f, indent=2)
    f.write("\n")
print(f"alpha {alpha:g} chosen, saved {OUT}")
