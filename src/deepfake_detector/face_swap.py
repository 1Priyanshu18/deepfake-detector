import cv2
import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch import nn

HF_REPO = "yermandy/TwinD"
HF_REVISION = "e9557c68533b6ec2388973e7f5eba456536892bb"
BACKBONE = "vit_pe_core_large_patch14_336"
IMG_SIZE = 224  # TwinD runs PE-Core-L at 224, not the backbone's native 336
MIN_FACE = 32  # px; about the smallest size checked on VAL
MIN_FRAMES = 4  # of the 8 frames taken from a video


class TwinD(nn.Module):
    """PE-Core-L with a real/fake layer, as released by its authors (LoRA already folded in)."""

    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(BACKBONE, pretrained=False, dynamic_img_size=True)
        self.backbone.head = nn.Identity()
        self.head = nn.Linear(self.backbone.num_features, 2)

    def forward(self, x):
        return self.head(self.backbone(x))


def load_twind(device="cpu"):
    model = TwinD()
    path = hf_hub_download(HF_REPO, "TwinD.safetensors", revision=HF_REVISION)
    model.load_state_dict(load_file(path))
    return model.to(device).eval()


def crop_transform(model):
    config = timm.data.resolve_model_data_config(model.backbone)
    config["input_size"] = (3, IMG_SIZE, IMG_SIZE)
    return timm.data.create_transform(**config, is_training=False)


@torch.inference_mode()
def score_crops(model, crops, batch_size=32):
    """Fake probability of each face crop (BGR arrays, as M0 makes them)."""
    transform = crop_transform(model)
    device = next(model.parameters()).device
    images = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
    scores = []
    for start in range(0, len(images), batch_size):
        batch = torch.stack([transform(i) for i in images[start : start + batch_size]]).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(batch)
        scores.append(logits.float().softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(scores) if scores else np.zeros(0)


def combine_people(face_sizes, per_person, min_frames=MIN_FRAMES):
    """A file is as fake as its most suspicious person. None if nobody is seen well enough."""
    usable = [
        float(np.mean(scores))
        for size, scores in zip(face_sizes, per_person, strict=True)
        if size >= MIN_FACE and len(scores) >= min_frames
    ]
    return max(usable, default=None)


def score_people(model, people, min_frames=MIN_FRAMES):
    """File score, and the frame scores of every person. Use min_frames=1 for a photo."""
    per_person = [score_crops(model, person.crops) for person in people]
    return combine_people([p.face_size for p in people], per_person, min_frames), per_person
