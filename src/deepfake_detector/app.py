"""The API and the web page in one app: `uv run uvicorn deepfake_detector.app:app`."""

import json
import logging
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path

import gradio as gr
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from deepfake_detector.ai_image import cut_crops, describe_crops, load_backbone, score_probe
from deepfake_detector.ai_video import (
    AIVideoNet,
    cut_centre_crops,
    score_clips,
    store_like_training,
)
from deepfake_detector.face_swap import HF_REPO, HF_REVISION, load_twind, score_people
from deepfake_detector.media import MAX_BYTES, MediaError, prepare
from deepfake_detector.scrfd import SCRFD
from deepfake_detector.utils import load_config
from deepfake_detector.verdict import check, combine

CONFIG = "configs/app.yaml"
log = logging.getLogger("uvicorn.error")


class Models:
    def __init__(self, config):
        def fetch(name):
            return hf_hub_download(config["hub_repo"], name, revision=config["hub_revision"])

        self.config = config
        scrfd = hf_hub_download(HF_REPO, "scrfd_10g.pth", revision=HF_REVISION)
        self.faces = SCRFD(scrfd, device="cpu")
        self.twind = load_twind()
        self.backbone = load_backbone()
        self.probe = {k: v.numpy() for k, v in load_file(fetch(config["ai_image_probe"])).items()}
        self.video_net = AIVideoNet().eval()
        lora = load_file(fetch(config["ai_video_lora"]))
        self.video_net.load_state_dict(lora, strict=False)  # the backbone comes from timm
        self.video_net.fold_lora()
        self.calibration = {}
        for name, file in config["calibration"].items():
            with open(fetch(file), encoding="utf-8") as f:
                self.calibration[name] = json.load(f)


@cache
def get_models():
    return Models(load_config(CONFIG))


def sigmoid(logit):
    return float(1 / (1 + np.exp(-logit)))


def score_face_swap(models, media):
    """E1's file score (None if no face is usable) and the frame scores of every person."""
    min_frames = {"min_frames": 1} if media.kind == "image" else {}
    return score_people(models.twind, media.people, **min_frames)


def score_ai_image(models, media):
    numbers = describe_crops(models.backbone, cut_crops(media.frames[0]))
    return sigmoid(score_probe(models.probe, numbers[None])[0])


def score_ai_video(models, media):
    crops = store_like_training(cut_centre_crops(media.frames))
    return sigmoid(score_clips(models.video_net, [crops])[0])


def analyze(models, path):
    config, calibration = models.config, models.calibration
    seconds = {}
    start = time.perf_counter()
    media = prepare(path, models.faces, config["face_frames"], config["video_frames"])
    seconds["m0"] = time.perf_counter() - start

    checks, timeline = [], []
    if "e1" in media.detectors:
        start = time.perf_counter()
        score, per_person = score_face_swap(models, media)
        checks.append(check("e1", calibration["face_swap"][media.kind], score))
        timeline = [
            {"person": p.id, "seconds": p.times, "scores": s.tolist()}
            for p, s in zip(media.people, per_person, strict=True)
        ]
        seconds["e1"] = time.perf_counter() - start
    if "e2" in media.detectors:
        start = time.perf_counter()
        checks.append(check("e2", calibration["ai_image"], score_ai_image(models, media)))
        seconds["e2"] = time.perf_counter() - start
    if "e5" in media.detectors:
        start = time.perf_counter()
        checks.append(check("e5", calibration["ai_video"], score_ai_video(models, media)))
        seconds["e5"] = time.perf_counter() - start

    result = combine(checks, media.kind, media.width, media.height)
    result |= {"kind": media.kind, "checks": checks, "face_timeline": timeline}
    # one line per check for monitoring; the file itself is never kept
    record = {
        "kind": media.kind,
        "verdict": result["verdict"],
        "seconds": {k: round(v, 2) for k, v in seconds.items()},
        "checks": {c["detector"]: [c["verdict"], c["score"]] for c in checks},
        "skipped": [] if "e1" in media.detectors else ["e1"],
    }
    log.info("check %s", json.dumps(record))
    return result


def describe(result):
    lines = [f"## {result['verdict']}", result["reason"], *result["notes"]]
    for c in result["checks"]:
        prob = "no usable face" if c["probability"] is None else f"{100 * c['probability']:.0f} %"
        lines.append(f"- **{c['name']}**: {c['verdict']} ({prob})")
    if not any(c["detector"] == "e1" for c in result["checks"]):
        lines.append("- **face swap**: skipped, no face found")
    return "\n".join(lines)


def check_upload(path):
    if path is None:
        return "Upload an image or a video.", None
    try:
        result = analyze(get_models(), Path(path))
    except MediaError as e:
        return f"Cannot check this file: {e}.", None
    return describe(result), result


@asynccontextmanager
async def load_on_start(app):
    get_models()
    yield


app = FastAPI(title="deepfake-detector", lifespan=load_on_start)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze_upload(file: UploadFile):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload"
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
            if f.tell() > MAX_BYTES:
                raise HTTPException(413, "the file is larger than 100 MB")
        try:
            return analyze(get_models(), path)
        except MediaError as e:
            raise HTTPException(400, str(e)) from e


page = gr.Interface(
    check_upload,
    gr.File(label="Image or video (up to 100 MB and 60 seconds)", type="filepath"),
    [gr.Markdown(), gr.JSON(label="Details")],
    title="Deepfake detector",
    description="Checks a photo or a short video for face swaps and AI-made content.",
    flagging_mode="never",
)
app = gr.mount_gradio_app(app, page, path="/")
