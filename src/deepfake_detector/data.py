import csv
import hashlib
import random
import re
from pathlib import PurePosixPath

from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile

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


def pick_evenly(rows, count, rng):
    """`count` rows, one per source in turn, so rare sources are used up before common ones."""
    by_source = {}
    for row in rows:
        by_source.setdefault(row["model"], []).append(row)
    for source_rows in by_source.values():
        rng.shuffle(source_rows)
    picked = []
    while len(picked) < count:
        left = [source_rows for source_rows in by_source.values() if source_rows]
        assert left, f"only {len(picked)} of {count} images available"
        picked += [source_rows.pop() for source_rows in left]
    return picked[:count]


def build_openfake(labels_by_split, per_label, seed):
    """Rows for each split, skipping images and prompts an earlier split has already used."""
    rng = random.Random(seed)
    rows = []
    seen_images, used_groups = set(), set()
    for split, labels in labels_by_split.items():
        usable = []
        for info in labels:
            prompt = (info["prompt"] or "").strip()
            group = hashlib.sha256((prompt or info["row_id"]).encode()).hexdigest()[:16]
            if info["image_sha256"] not in seen_images and group not in used_groups:
                usable.append({**info, "group": group})
            seen_images.add(info["image_sha256"])
        for label in ("real", "fake"):
            mine = [info for info in usable if info["label"] == label]
            for info in pick_evenly(mine, per_label[split], rng):
                rows.append(
                    {
                        "path": f"{info['file']}/{info['row_id']}",
                        "label": label,
                        "group": info["group"],
                        "split": split,
                        "source": info["model"],
                    }
                )
        used_groups |= {info["group"] for info in usable}
    return rows


def list_lipsync(repo, revision, leave_out):
    """LipSync-A's clips, each with the content ids of the files it was made from, its own first."""
    files = {}  # tool -> folder -> clip name -> (path, content id)
    for file in HfApi().list_repo_tree(
        repo, repo_type="dataset", revision=revision, recursive=True
    ):
        path = PurePosixPath(file.path)
        if isinstance(file, RepoFile) and len(path.parts) == 3 and path.parts[0] not in leave_out:
            folder = files.setdefault(path.parts[0], {}).setdefault(path.parts[1], {})
            folder[path.stem] = (file.path, file.blob_id)

    clips = []
    seen_reals = set()
    for tool, folders in sorted(files.items()):
        for _, (path, content) in sorted(folders["0_real"].items()):
            if content not in seen_reals:  # tools share real clips, and each is kept once
                seen_reals.add(content)
                clips.append({"path": path, "label": "real", "tool": tool, "made_from": [content]})
        for name, (path, content) in sorted(folders["1_fake"].items()):
            sources = [folders.get(f, {}).get(name) for f in ("0_real", "2_identity", "3_audio")]
            made_from = [content] + [source[1] for source in sources if source]
            clips.append({"path": path, "label": "fake", "tool": tool, "made_from": made_from})
    return clips


def link_clips(clips):
    """Group of each clip: clips that share any source file, directly or through others."""
    leader = {}

    def find(item):
        leader.setdefault(item, item)
        while leader[item] != item:
            item = leader[item]
        return item

    for clip in clips:
        roots = sorted(find(item) for item in clip["made_from"])
        for root in roots:
            leader[root] = roots[0]
    return [find(clip["made_from"][0]) for clip in clips]


def build_lipsync(clips, test_tools, val_only_tools, val_share, seed):
    """TEST gets every group that touches a held-out tool, then VAL a random share of the rest.

    Fakes from a held-out tool appear only in its own split; other fakes never enter TEST.
    """
    rng = random.Random(seed)
    groups = link_clips(clips)
    test_groups = {g for c, g in zip(clips, groups, strict=True) if c["tool"] in test_tools}
    others = sorted(set(groups) - test_groups)
    val_groups = set(rng.sample(others, round(len(others) * val_share)))

    rows = []
    for clip, group in zip(clips, groups, strict=True):
        split = "TEST" if group in test_groups else "VAL" if group in val_groups else "TRAIN"
        if clip["label"] == "fake":
            if split == "TEST" and clip["tool"] not in test_tools:
                continue
            if split == "TRAIN" and clip["tool"] in val_only_tools:
                continue
        rows.append(
            {
                "path": clip["path"],
                "label": clip["label"],
                "group": group[:16],
                "split": split,
                "source": clip["tool"],
            }
        )
    return rows


def youtube_video(clip):
    """AIGVDBench names clips <youtube id>_<scene>_<start>to<end>.mp4; a few have other names."""
    match = re.match(r"(.+)_\d+_\d+to\d+\.mp4$", clip)
    return match.group(1) if match else clip.removesuffix(".mp4")


def build_ai_video(split_of, generators, closed, ugc, videos, closed_per_tool, seed):
    """Real clip plus one fake per video for TRAIN / VAL / TEST, then TEST_CLOSED and TEST_UGC.

    `split_of` is the dataset's own split by clip. Videos with clips in more than one split are
    dropped. `generators` and `closed` map a zip to the clip names inside it.
    """
    rng = random.Random(seed)
    splits_of_video = {}
    for clip, split in split_of.items():
        splits_of_video.setdefault(youtube_video(clip), set()).add(split)
    rows = []
    for split, count in videos.items():
        clips = sorted(
            c
            for c, s in split_of.items()
            if s == split and len(splits_of_video[youtube_video(c)]) == 1
        )
        for i, clip in enumerate(rng.sample(clips, count)):
            group = youtube_video(clip)
            fake_zip = list(generators)[i % len(generators)]
            assert clip in generators[fake_zip], f"{clip} is missing from {fake_zip}"
            for path, label, source in [
                (f"Real/Real.zip/videos/{clip}", "real", "real"),
                (f"{fake_zip}/videos/{clip}", "fake", fake_zip),
            ]:
                rows.append(
                    {"path": path, "label": label, "group": group, "split": split, "source": source}
                )
    for tool, members in closed.items():
        for member in rng.sample(sorted(members), closed_per_tool):
            # closed-source clips are numbered by prompt, the same numbers in every zip
            number = member.rsplit("/", 1)[-1].removesuffix(".mp4")
            row = {"path": f"{tool}/{member}", "label": "fake", "group": f"closed_{number}"}
            rows.append(row | {"split": "TEST_CLOSED", "source": tool})
    for path in sorted(ugc):
        row = {"path": f"ugc/{path}", "label": "real", "group": f"ugc_{path}"}
        rows.append(row | {"split": "TEST_UGC", "source": "YouTube-UGC"})
    return rows


def check_manifest(rows):
    paths = [row["path"] for row in rows]
    assert len(paths) == len(set(paths)), "a file is listed twice"
    split_of = {}
    for row in rows:
        split = split_of.setdefault(row["group"], row["split"])
        assert split == row["split"], f"{row['group']} is in more than one split"


def write_manifest(path, rows, columns=COLUMNS):
    check_manifest(rows)
    with open(path, "x", encoding="utf-8", newline="") as f:  # "x": never replace a frozen split
        writer = csv.DictWriter(f, columns, lineterminator="\n")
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
