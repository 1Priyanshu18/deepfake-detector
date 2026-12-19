"""Put the trained weights, the calibration files and the model card on Hugging Face Hub.

Prints the commit to pin in configs/app.yaml. Needs `hf auth login` first.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file

parser = argparse.ArgumentParser()
parser.add_argument("--repo", default="1Priyanshu18/deepfake-detector")
args = parser.parse_args()

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    probe = np.load("data/ai_image_probe.npz")
    save_file(
        {k: torch.from_numpy(probe[k]).reshape(-1) for k in probe.files},
        folder / "ai_image_probe.safetensors",
    )
    lora = torch.load("data/ai_video_lora/lora.pt", map_location="cpu")
    save_file({k: v.contiguous() for k, v in lora.items()}, folder / "ai_video_lora.safetensors")
    for name in ("face_swap", "ai_image", "ai_video"):
        shutil.copy(f"results/{name}_calibration.json", folder)
    shutil.copy("hub/README.md", folder)

    api = HfApi()
    api.create_repo(args.repo, private=True, exist_ok=True)
    commit = api.upload_folder(repo_id=args.repo, folder_path=folder, commit_message="Add weights")
    print("pin this revision:", commit.oid)
