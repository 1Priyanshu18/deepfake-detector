"""Upload the app to its Hugging Face Space in one commit; the Space then builds the Dockerfile."""

import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

# the Space reads its settings from the top of its README
SPACE_README = """---
title: Deepfake detector
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
license: cc-by-nc-4.0
---

Checks a photo or a short video for face swaps and AI-made content.
Code, test results and credits: https://github.com/1Priyanshu18/deepfake-detector
"""

parser = argparse.ArgumentParser()
parser.add_argument("--space", default="1Priyanshu18/deepfake-detector")
parser.add_argument("--message", default="Deploy")
args = parser.parse_args()

files = ["Dockerfile", "pyproject.toml", "uv.lock", "configs/app.yaml"]
files += [p.as_posix() for p in Path("src").rglob("*.py")]
operations = [CommitOperationAdd(path, path) for path in files]
operations.append(CommitOperationAdd("README.md", SPACE_README.encode()))

api = HfApi()
api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
commit = api.create_commit(args.space, operations, commit_message=args.message, repo_type="space")
print("deployed", commit.oid)
