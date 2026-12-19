# syntax=docker/dockerfile:1
# The analyzer Lambda: the same analysis as the web app, with every model built into the image.
# Build from the repo root with the Hugging Face token as a build secret, for example
#   docker build -f aws/analyzer.Dockerfile --secret id=hf_token,env=HF_TOKEN -t analyzer .
FROM public.ecr.aws/lambda/python:3.12

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=/var/lang/bin/python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PYTHONPATH=/opt/venv/lib/python3.12/site-packages \
    HF_HOME=/opt/hf

WORKDIR /opt/build
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --group torch --no-install-project
COPY src src
RUN uv sync --locked --no-dev --group torch --no-editable

WORKDIR ${LAMBDA_TASK_ROOT}
COPY configs/app.yaml configs/app.yaml
# downloading the pinned models now means a cold start only has to read them from disk
RUN --mount=type=secret,id=hf_token,env=HF_TOKEN \
    python -c "from deepfake_detector.analysis import get_models; get_models()"
ENV HF_HUB_OFFLINE=1

CMD ["deepfake_detector.jobs.run_analysis"]
