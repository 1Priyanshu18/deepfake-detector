"""Freeze E5's lists: AIGVDBench clips read inside its zips, and YouTube-UGC uploads."""

import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

from deepfake_detector.data import build_ai_video, write_manifest
from deepfake_detector.utils import load_config

config = load_config("configs/ai_video.yaml")
fs = HfFileSystem()


def list_zip(name):
    remote = f"datasets/{config['repo']}@{config['revision']}/AIGVDBench/{name}"
    with fs.open(remote, block_size=2**20) as f:
        return {i.filename for i in zipfile.ZipFile(f).infolist() if not i.is_dir()}


def list_ugc():
    """Clips in the chosen categories and sizes, from the public Google Cloud bucket."""
    paths, token = [], ""
    while True:
        url = f"https://storage.googleapis.com/storage/v1/b/{config['ugc_bucket']}/o"
        url += f"?prefix=original_videos/&fields=items(name),nextPageToken&pageToken={token}"
        page = json.load(urllib.request.urlopen(url, timeout=60))
        for item in page.get("items", []):
            parts = item["name"].split("/")
            if (
                len(parts) == 4
                and parts[1] in config["ugc_categories"]
                and parts[2] in config["ugc_resolutions"]
            ):
                paths.append(item["name"])
        token = page.get("nextPageToken")
        if not token:
            return paths


split_of = {}
for split in ("train", "val", "test"):
    file = hf_hub_download(
        config["repo"],
        f"Split/{split}.jsonl",
        repo_type="dataset",
        revision=config["revision"],
        local_dir=config["splits"],
    )
    for line in Path(file).read_text(encoding="utf-8").splitlines():
        split_of[json.loads(line)["Video_id"]] = split.upper()

generators = {}
for name in config["train_generators"]:
    generators[name] = {m.rsplit("/", 1)[-1] for m in list_zip(name) if m.endswith(".mp4")}
assert {m.rsplit("/", 1)[-1] for m in list_zip(config["real"])} == set(split_of)
info = HfApi().dataset_info(config["repo"], revision=config["revision"])
closed_names = sorted(
    s.rfilename.removeprefix("AIGVDBench/")
    for s in info.siblings
    if s.rfilename.startswith("AIGVDBench/ClosedSource/")
)
closed = {name: {m for m in list_zip(name) if m.endswith(".mp4")} for name in closed_names}

rows = build_ai_video(
    split_of,
    generators,
    closed,
    list_ugc(),
    config["videos"],
    config["closed_per_tool"],
    config["seed"],
)
write_manifest(config["manifest"], rows, ["path", "label", "group", "split", "source"])
for (split, label), count in sorted(Counter((r["split"], r["label"]) for r in rows).items()):
    sources = Counter(r["source"] for r in rows if (r["split"], r["label"]) == (split, label))
    print(f"{split} {label}: {count} from {len(sources)} sources")
