import cv2
import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download
from torch.nn import functional as F

BACKBONE = "vit_pe_core_large_patch14_336.fb"
# timm reads a revision after "@", so every run gets the same backbone weights
PINNED = {"hf_hub_id": f"timm/{BACKBONE}@e63206c8e3a0e9b699e40f31080eebd78fd2258e"}
DDA_REPO = "Junwei-Xi/Dual-Data-Alignment"
DDA_REVISION = "4390d9023899196b437480bb6a441915ef5d816c"
SIZE = 336

PE_NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
DDA_NORM = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


def enlarge_small(image):
    height, width = image.shape[:2]
    short = min(height, width)
    if short >= SIZE:
        return image
    size = (round(width * SIZE / short), round(height * SIZE / short))
    return cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)


def cut_crops(image):
    """The centre and the four corners at original size: shrinking would erase the traces."""
    image = enlarge_small(image)
    bottom, right = image.shape[0] - SIZE, image.shape[1] - SIZE
    corners = [(bottom // 2, right // 2), (0, 0), (0, right), (bottom, 0), (bottom, right)]
    return np.stack([image[y : y + SIZE, x : x + SIZE] for y, x in corners])


def cut_varied_crop(image, rng):
    """One TRAIN crop. Random size, blur and JPEG hide that real and AI files differ in these."""
    height, width = image.shape[:2]
    short = min(height, width)
    smallest = SIZE // 2
    if short > smallest and rng.random() < 0.5:
        scale = np.exp(rng.uniform(np.log(smallest), np.log(short))) / short
        size = (round(width * scale), round(height * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if rng.random() < 0.2:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, 1.5))
    quality = int(rng.integers(60, 101))
    image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1)

    image = enlarge_small(image)
    y = rng.integers(image.shape[0] - SIZE + 1)
    x = rng.integers(image.shape[1] - SIZE + 1)
    return image[y : y + SIZE, x : x + SIZE][None]


def load_backbone(device="cpu"):
    """The original PE-Core-L; num_classes=0 keeps its 1,024 numbers per image."""
    model = timm.create_model(
        BACKBONE, pretrained=True, num_classes=0, pretrained_cfg_overlay=PINNED
    )
    return model.to(device).eval()


def convert_dda(state):
    """Fold DDA's LoRA into its DINOv2 and rename the layers the way timm has them."""
    state = {k.removeprefix("base_model.").removeprefix("model."): v for k, v in state.items()}
    out = {}
    for name, value in state.items():
        if ".lora." in name or name == "mask_token":
            continue
        if name.endswith("original_layer.weight"):
            lora = name.replace("original_layer.weight", "lora.lora_")
            up, down = state[lora + "B"], state[lora + "A"]
            value = value + up @ down / down.shape[0]  # the authors use alpha 1
        if name.startswith("fc."):
            name = name.replace("fc.", "head.")
        out[name.replace("original_layer.", "")] = value

    # DINOv2's own way of fitting its 37x37 positions to 336 px; timm's differs slightly
    side = SIZE // 14
    grid = out["pos_embed"][:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, scale_factor=(side + 0.1) / 37, mode="bicubic")
    grid = grid.permute(0, 2, 3, 1).flatten(1, 2)
    out["pos_embed"] = torch.cat([out["pos_embed"][:, :1], grid], dim=1)
    return out


def load_dda(device="cpu"):
    path = hf_hub_download(DDA_REPO, "DDA_ckpt.pth", revision=DDA_REVISION)
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    model = timm.create_model("vit_large_patch14_dinov2", img_size=SIZE, num_classes=1)
    model.load_state_dict(convert_dda(state))
    return model.to(device).eval()


@torch.inference_mode()
def run_model(model, crops, norm, batch_size=32):
    """Model output for each crop (BGR arrays)."""
    device = next(model.parameters()).device
    mean, std = (torch.tensor(v, device=device).view(3, 1, 1) for v in norm)
    outputs = []
    for start in range(0, len(crops), batch_size):
        rgb = np.ascontiguousarray(crops[start : start + batch_size][..., ::-1])
        batch = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model((batch - mean) / std)
        outputs.append(out.float().cpu().numpy())
    return np.concatenate(outputs)


def describe_crops(backbone, crops):
    return run_model(backbone, crops, PE_NORM)


def score_dda(dda, crops):
    """DDA's raw output for each crop, before the sigmoid; higher means AI-made."""
    return run_model(dda, crops, DDA_NORM)[:, 0]


def score_probe(probe, numbers):
    """The probe's score per image, averaged over its crops; numbers is (images, crops, 1024)."""
    return (numbers.astype(np.float32) @ probe["weights"] + probe["bias"]).mean(axis=1)
