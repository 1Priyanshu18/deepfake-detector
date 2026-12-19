"""The API and the web page in one app: `uv run uvicorn deepfake_detector.app:app`."""

import logging
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import gradio as gr
from fastapi import FastAPI, HTTPException, UploadFile

from deepfake_detector.analysis import analyze, get_models
from deepfake_detector.media import MAX_BYTES, MediaError

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")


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
