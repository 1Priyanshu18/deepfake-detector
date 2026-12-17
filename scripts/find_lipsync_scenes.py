"""Describe a middle frame of every LipSync-A clip with DINOv2, to find clips of the same scene."""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download

from deepfake_detector.data import list_lipsync
from deepfake_detector.utils import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--clips", type=int, help="only this many, for a short run")
parser.add_argument("--workers", type=int, default=8)
args = parser.parse_args()

config = load_config("configs/lipsync.yaml")
clips = list_lipsync(config["repo"], config["revision"], config["leave_out"])[: args.clips]
device = "cuda" if torch.cuda.is_available() else "cpu"
model = timm.create_model(
    "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224
)
model = model.to(device).eval()
mean = torch.tensor(model.pretrained_cfg["mean"]).view(3, 1, 1)
std = torch.tensor(model.pretrained_cfg["std"]).view(3, 1, 1)


def read_middle(clip):
    with tempfile.TemporaryDirectory() as folder:
        path = hf_hub_download(
            config["repo"],
            clip["path"],
            repo_type="dataset",
            revision=config["revision"],
            local_dir=folder,
        )
        cap = cv2.VideoCapture(path)
        frames = []
        while len(frames) < 400:  # enough of the longest clips
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
    frame = frames[len(frames) // 2]
    if clip["tool"] == "IP_LAP" and clip["label"] == "fake":  # a sketch fills its left half
        frame = frame[:, frame.shape[1] // 2 :]
    frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return (torch.from_numpy(frame).permute(2, 0, 1) / 255 - mean) / std


numbers = []
with ThreadPoolExecutor(args.workers) as pool, torch.inference_mode():
    for start in range(0, len(clips), 64):
        batch = torch.stack(list(pool.map(read_middle, clips[start : start + 64])))
        numbers.append(model(batch.to(device)).cpu().numpy().astype(np.float16))
        print(f"{start + len(batch)}/{len(clips)} clips", flush=True)
contents = np.array([clip["made_from"][0] for clip in clips])
np.savez(config["scenes"], contents=contents, numbers=np.concatenate(numbers))
