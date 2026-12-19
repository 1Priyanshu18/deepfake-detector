"""E5's one TEST pass: CaDet, E2 on frames, the probe and the LoRA model on every test set.

All four are compared by AUROC, as CaDet has no VAL scores for a cut-off. Verdicts at the
VAL cut-offs are given for the LoRA model only, the one the app uses.
"""

import csv
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from deepfake_detector.ai_image import score_probe
from deepfake_detector.calibration import apply_platt, calibration_error, give_verdict
from deepfake_detector.data import read_manifest

VERSIONS = ["clean", "damaged"]
VERDICTS = ["manipulated", "unsure", "nothing found"]
DETECTORS = ["cadet", "e2", "probe", "lora"]
OUT = "results/ai_video_test.json"
# per-clip scores stay out of the repo, as DF26's file list may not be shared
CLIPS_OUT = "data/ai_video_test_scores.csv"

video_probe = np.load("data/ai_video_probe.npz")
image_probe = np.load("data/ai_image_probe.npz")
calibration = json.load(open("results/ai_video_calibration.json", encoding="utf-8"))


def load_set(name, numbers_file, rows, cadet_file=None):
    """One test set as a list of clips, each with its label, source and every detector's scores."""
    numbers = np.load(numbers_file)
    cadet = {}
    if cadet_file:
        with open(cadet_file, encoding="utf-8") as f:
            cadet = {r["path"]: r for r in csv.DictReader(f) if not r["error"]}
    scores = {
        "e2": {v: score_probe(image_probe, numbers[v]) for v in VERSIONS},
        "probe": {v: score_probe(video_probe, numbers[v]) for v in VERSIONS},
        "lora": {v: numbers[f"lora_{v}"] for v in VERSIONS},
    }
    clips = []
    for i, path in enumerate(numbers["path"]):
        # the comparison uses only clips that every detector scored
        if cadet_file and path not in cadet:
            continue
        clip = rows[path] | {"set": name}
        for detector, versions in scores.items():
            for v in VERSIONS:
                clip[f"{detector}_{v}"] = float(versions[v][i])
        if cadet_file:
            for v in VERSIONS:
                clip[f"cadet_{v}"] = float(cadet[path][v])
        clips.append(clip)
    print(f"{name}: {len(clips)} clips scored by every detector", flush=True)
    return clips


manifest = {r["path"]: r for r in read_manifest("manifests/ai_video.csv")}
df26 = {}
for r in read_manifest("data/df26.csv"):
    df26[r["path"]] = r | {"source": r["path"].split("/")[1] if r["label"] == "fake" else "real"}
sets = {
    name: load_set(
        name, f"data/ai_video_{name.lower()}.npz", manifest, f"data/cadet_{name.lower()}.csv"
    )
    for name in ["TEST", "TEST_CLOSED", "TEST_UGC"]
}
sets["DF26"] = load_set("DF26", "data/ai_video_df26.npz", df26)


def pick(clips, label):
    return [c for c in clips if c["label"] == label]


def auroc(reals, real_version, fakes, fake_version, detector):
    scores = [c[f"{detector}_{real_version}"] for c in reals]
    scores += [c[f"{detector}_{fake_version}"] for c in fakes]
    return roc_auc_score([0] * len(reals) + [1] * len(fakes), scores)


def auroc_range(reals, fakes, version, detector):
    """95% range over 1000 resamples; a real clip and the fakes made from it move together."""
    clips = reals + fakes
    members = {}
    for i, clip in enumerate(clips):
        members.setdefault(clip["group"], []).append(i)
    members = [np.array(m) for m in members.values()]
    is_fake = np.array([c["label"] == "fake" for c in clips])
    scores = np.array([c[f"{detector}_{version}"] for c in clips])
    rng = np.random.default_rng(0)
    values = []
    for _ in range(1000):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        values.append(roc_auc_score(is_fake[rows], scores[rows]))
    return list(np.quantile(values, [0.025, 0.975]))


open_fakes, closed_fakes = pick(sets["TEST"], "fake"), pick(sets["TEST_CLOSED"], "fake")
test_reals, ugc_reals = pick(sets["TEST"], "real"), sets["TEST_UGC"]
results = {"clips": {name: len(clips) for name, clips in sets.items()}}

# the key test: the fakes stay as they are and only the real side changes
real_sides = {
    "crisp": (test_reals, "clean"),
    "whatsapp": (test_reals, "damaged"),
    "ugc": (ugc_reals, "clean"),
    "ugc_whatsapp": (ugc_reals, "damaged"),
}
results["swap"] = {}
for detector in DETECTORS:
    results["swap"][detector] = {
        side: {
            kind: auroc(reals, version, fakes, "clean", detector)
            for kind, fakes in [("open", open_fakes), ("closed", closed_fakes)]
        }
        for side, (reals, version) in real_sides.items()
    }
    cells = [
        f"{100 * r['open']:.1f}/{100 * r['closed']:.1f}" for r in results["swap"][detector].values()
    ]
    print(
        f"swap {detector}: " + ", ".join(f"{s} {c}" for s, c in zip(real_sides, cells, strict=True))
    )

# both sides in the same copy, as an upload would be
test_sets = {
    "open": (test_reals, open_fakes),
    "closed": (test_reals, closed_fakes),
    "df26": (pick(sets["DF26"], "real"), pick(sets["DF26"], "fake")),
}
results["same_copy"] = {}
for name, (reals, fakes) in test_sets.items():
    results["same_copy"][name] = {}
    for detector in DETECTORS:
        if name == "df26" and detector == "cadet":
            continue
        results["same_copy"][name][detector] = {}
        for v in VERSIONS:
            value = auroc(reals, v, fakes, v, detector)
            low, high = auroc_range(reals, fakes, v, detector)
            results["same_copy"][name][detector][v] = {"auroc": value, "auroc_95": [low, high]}
            print(f"{name} {detector} {v}: AUROC {100 * value:.1f} %", end=" ")
            print(f"({100 * low:.1f} to {100 * high:.1f})")

all_clips = [c for clips in sets.values() for c in clips]
for clip in all_clips:
    for v in VERSIONS:
        prob = apply_platt(calibration, 1 / (1 + np.exp(-clip[f"lora_{v}"])))
        clip[f"lora_{v}_prob"] = float(prob)
        clip[f"lora_{v}_verdict"] = give_verdict(calibration, prob)

results["lora_verdicts"] = {}
for name, clips in sets.items():
    results["lora_verdicts"][name] = {}
    for v in VERSIONS:
        result = {}
        for label in ["real", "fake"]:
            mine = [c[f"lora_{v}_verdict"] for c in pick(clips, label)]
            if mine:
                result[label] = {verdict: mine.count(verdict) / len(mine) for verdict in VERDICTS}
        sources = sorted({c["source"] for c in pick(clips, "fake")})
        result["manipulated_by_source"] = {
            s: float(
                np.mean(
                    [c[f"lora_{v}_verdict"] == "manipulated" for c in clips if c["source"] == s]
                )
            )
            for s in sources
        }
        if "real" in result and "fake" in result:
            probs = np.array([c[f"lora_{v}_prob"] for c in clips])
            result["calibration_error"] = calibration_error(
                probs, np.array([c["label"] == "fake" for c in clips])
            )
        results["lora_verdicts"][name][v] = result
        shares = "; ".join(
            f"{label}: " + ", ".join(f"{k} {100 * s:.1f} %" for k, s in result[label].items())
            for label in ["real", "fake"]
            if label in result
        )
        print(f"LoRA {name} {v}: {shares}")

with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    json.dump(results, f, indent=2)
    f.write("\n")
columns = ["set", "path", "label", "source"]
columns += [f"{d}_{v}" for d in DETECTORS for v in VERSIONS]
columns += [f"lora_{v}_{k}" for v in VERSIONS for k in ["prob", "verdict"]]
with open(CLIPS_OUT, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(all_clips)
print(f"saved {OUT} and {CLIPS_OUT}")
