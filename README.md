# deepfake-detector

A small web app that takes a photo or a short video and says whether it looks manipulated. It
runs up to three checks and combines them into one plain verdict: **likely manipulated**,
**unsure** or **no manipulation found**.

| Check | Looks for | Model |
| --- | --- | --- |
| Face swap | swapped or re-enacted faces, in videos and photos | TwinD, used as released, calibrated by me |
| AI-made image | photos generated entirely by AI | a linear probe I trained on PE-Core-L features |
| AI-made video | videos generated entirely by AI | PE-Core-L with a LoRA I fine-tuned |

One flag is enough for "likely manipulated"; "no manipulation found" needs every check that
applies to agree. Videos with a short side of 480 px or less get a note that the answer is less
reliable.

**Live demo:** https://priyanshu18--deepfake-detector-web.us-east.modal.run

It runs on Modal (`modal_app.py`), on one CPU machine that sleeps when nobody is using it, so the
first visit after a quiet spell waits about 35 s while the models load. After that a photo takes
about 12 s and a video about 35 s.

## Running it

It runs on CPU. You need a Hugging Face token with access to TwinD (gated) and to the repo that
holds my weights, `1Priyanshu18/deepfake-detector`.

With Docker:

```
export HF_TOKEN=...      # PowerShell: $env:HF_TOKEN = "..."
docker compose up --build
```

Without Docker:

```
uv sync
uv run uvicorn deepfake_detector.app:app --port 7860
```

Then open http://localhost:7860, or send a file to `POST /analyze` (form field `file`) for JSON.
The first start downloads about 3 GB of models. After that a photo takes 5-6 s and a video
13-18 s on my laptop. Every model is pinned to a fixed revision in `configs/app.yaml`.

## Results

Each check was tuned and calibrated on a validation split, then scored once on a held-out test
split (the frozen splits are in `manifests/`). "Damaged" means the same files re-encoded the way
a messaging app does it: smaller and more compressed. AUROC is 1.0 for a perfect ranking and 0.5
for a coin toss.

| Check | Test set | AUROC clean | AUROC damaged |
| --- | --- | --- | --- |
| Face swap | DFDC, 2,398 videos | 0.906 | 0.760 |
| AI-made image | OpenFake, 10,000 images | 0.986 | 0.987 |
| AI-made image | WildRF (from social media), 2,503 images | 0.988 | 0.989 |
| AI-made video | AIGVDBench, 2,000 clips | 0.997 | 1.000 |
| AI-made video | DF26, 2,691 clips from newer generators | 0.738 | 0.621 |

Per-source and per-generator breakdowns are in `results/`.

## What I tried and dropped

- **A lip-sync check.** It looked only at the mouth region, not at whether lips and head move
  together, and reached 0.60 AUROC on its test set, so it is not in the app.
- **int8 models.** Dynamic int8 quantisation halved the time per file but changed 12-45 % of the
  verdicts on the validation set (`results/int8_check.json`), so the app stays at full precision.

## Layout

- `src/deepfake_detector/`: the app (`app.py`), the analysis (`analysis.py`), one module per check
- `scripts/`: data preparation, training and evaluation
- `kaggle/`: notebooks for the GPU work
- `configs/`, `manifests/`, `results/`: settings, frozen splits, scores
