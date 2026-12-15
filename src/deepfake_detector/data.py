import csv
import random

COLUMNS = ["path", "label", "group", "split"]


def pick_dfdc_pairs(labels, part, split, rng):
    """Every real video of one DFDC part, each with one randomly picked fake made from it."""
    fakes = {}
    for name, info in sorted(labels.items()):
        if info["label"] == "FAKE":
            fakes.setdefault(info["original"], []).append(name)

    folder = f"dfdc_train_part_{part:02d}/dfdc_train_part_{part}"
    rows = []
    for real in sorted(name for name, info in labels.items() if info["label"] == "REAL"):
        for name, label in [(real, "real"), (rng.choice(fakes[real]), "fake")]:
            rows.append({"path": f"{folder}/{name}", "label": label, "group": real, "split": split})
    return rows


def build_dfdc(labels_by_part, parts_by_split, seed):
    rng = random.Random(seed)
    rows = []
    for split, parts in parts_by_split.items():
        for part in parts:
            rows += pick_dfdc_pairs(labels_by_part[part], part, split, rng)
    return rows


def check_manifest(rows):
    paths = [row["path"] for row in rows]
    assert len(paths) == len(set(paths)), "a file is listed twice"
    split_of = {}
    for row in rows:
        split = split_of.setdefault(row["group"], row["split"])
        assert split == row["split"], f"{row['group']} is in more than one split"


def write_manifest(path, rows):
    check_manifest(rows)
    with open(path, "x", encoding="utf-8", newline="") as f:  # "x": never replace a frozen split
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_face_scores(path):
    """Saved frame scores by video: its label, and each person's face size, times and scores."""
    videos = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            video = videos.setdefault(row["path"], {"label": row["label"], "people": {}})
            if row["status"] != "ok":
                continue
            person = video["people"].setdefault(
                row["person"], {"face_size": float(row["face_size"]), "times": [], "scores": []}
            )
            person["times"].append(float(row["time"]))
            person["scores"].append(float(row["score"]))
    return videos


def spread_groups(rows, count):
    """Rows of `count` groups taken evenly from the whole list, for short test runs."""
    groups = list(dict.fromkeys(row["group"] for row in rows))
    step = max(1, len(groups) / count)
    keep = {groups[int(i * step)] for i in range(min(count, len(groups)))}
    return [row for row in rows if row["group"] in keep]
