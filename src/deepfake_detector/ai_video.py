import shutil
import threading
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from huggingface_hub import HfFileSystem
from torch import nn

from deepfake_detector.ai_image import BACKBONE, PE_NORM, PINNED, SIZE, enlarge_small, run_model
from deepfake_detector.media import count_frames, even_indices, read_frames

FRAMES = 8
CROP_QUALITY = 95
open_zips = threading.local()


def fetch_clip(path, folder, config):
    """Copy one manifest clip to `folder`; each thread keeps the AIGVDBench zips it has opened."""
    target = Path(folder) / Path(path).name
    if path.startswith("ugc/"):
        url = f"https://storage.googleapis.com/{config['ugc_bucket']}/{path.removeprefix('ugc/')}"
        with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as f:
            shutil.copyfileobj(response, f)
        return target
    zip_name, member = path.split(".zip/")
    zips = open_zips.__dict__.setdefault("zips", {})
    if zip_name not in zips:
        remote = f"datasets/{config['repo']}@{config['revision']}/AIGVDBench/{zip_name}.zip"
        zips[zip_name] = zipfile.ZipFile(HfFileSystem().open(remote, block_size=2**20))
    target.write_bytes(zips[zip_name].read(member))
    return target


def cut_centre_crops(frames):
    """A centre crop at original size from each frame."""
    crops = []
    for frame in frames:
        frame = enlarge_small(frame)
        top, left = (frame.shape[0] - SIZE) // 2, (frame.shape[1] - SIZE) // 2
        crops.append(frame[top : top + SIZE, left : left + SIZE])
    return np.stack(crops)


def cut_frame_crops(path):
    """A centre crop from each of 8 evenly spaced frames."""
    total, _ = count_frames(path)
    return cut_centre_crops(read_frames(path, even_indices(total, FRAMES)).values())


def store_like_training(crops):
    """E5 was trained and tested on crops saved as JPEG, so the app passes its crops through too."""
    return np.stack(
        [
            cv2.imdecode(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, CROP_QUALITY])[1], 1)
            for c in crops
        ]
    )


def read_crops(arrays, copy):
    """Decode the crops saved by prepare_ai_video for the clean or damaged copy."""
    ends = np.cumsum(arrays[f"{copy}_sizes"])
    jpegs = arrays[f"{copy}_crops"]
    return np.stack(
        [
            cv2.imdecode(jpegs[end - size : end], 1)
            for end, size in zip(ends, arrays[f"{copy}_sizes"], strict=True)
        ]
    )


class LoRALinear(nn.Module):
    """A frozen layer plus a small trainable change: up(down(x)), which starts at zero."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class AIVideoNet(nn.Module):
    """PE-Core-L with LoRA in every attention layer and one output for "AI-made"."""

    def __init__(self, rank=16, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            BACKBONE, pretrained=pretrained, num_classes=0, pretrained_cfg_overlay=PINNED
        )
        self.backbone.requires_grad_(False)
        for block in self.backbone.blocks:
            block.attn.qkv = LoRALinear(block.attn.qkv, rank)
            block.attn.proj = LoRALinear(block.attn.proj, rank)
        self.head = nn.Linear(self.backbone.num_features, 1)

    def forward(self, images):
        return self.head(self.backbone(images))[:, 0]

    @torch.no_grad()
    def fold_lora(self):
        """Add each LoRA change into its frozen layer: same outputs, two fewer steps per layer."""
        for block in self.backbone.blocks:
            for name in ("qkv", "proj"):
                layer = getattr(block.attn, name)
                layer.base.weight += layer.up.weight @ layer.down.weight
                setattr(block.attn, name, layer.base)
        return self

    def trained_part(self):
        """Only the LoRA and the head: a few MB instead of the whole backbone."""
        return {
            k: v
            for k, v in self.state_dict().items()
            if ".down." in k or ".up." in k or k.startswith("head.")
        }


def score_clips(model, clips, batch_size=32):
    """Mean logit of each clip's crops; `clips` is a list of (8, 336, 336, 3) BGR arrays."""
    crops = np.concatenate(clips)
    logits = run_model(model, crops, PE_NORM, batch_size)
    return logits.reshape(len(clips), -1).mean(axis=1)
