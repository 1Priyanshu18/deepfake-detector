"""Serves the web app on Modal. Deploy with: uv run --with modal modal deploy modal_app.py"""

import modal

hf_token = modal.Secret.from_name("huggingface")  # holds HF_TOKEN; TwinD and my weights are gated


def download_models():
    from deepfake_detector.analysis import get_models

    get_models()


# the pinned models are downloaded once, into the image, so a cold start only reads them from disk
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(groups=["torch"])
    .workdir("/root")
    .add_local_python_source("deepfake_detector", copy=True)
    .add_local_file("configs/app.yaml", "/root/configs/app.yaml", copy=True)
    .run_function(download_models, secrets=[hf_token])
    .env({"HF_HUB_OFFLINE": "1"})
)

app = modal.App("deepfake-detector", image=image)


# one container at most keeps the cost bounded; it sleeps after 5 idle minutes
@app.function(cpu=4, memory=8192, timeout=600, scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web():
    from deepfake_detector.app import app as web_app

    return web_app
