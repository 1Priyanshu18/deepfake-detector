FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv

# Hugging Face Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
# made here so the model volume belongs to the user, not root
RUN mkdir -p /home/user/.cache/huggingface
ENV PATH=/home/user/app/.venv/bin:$PATH \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /home/user/app

# dependencies first, so a code change does not reinstall torch
COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project
COPY --chown=user src src
COPY --chown=user configs/app.yaml configs/app.yaml
RUN uv sync --locked

EXPOSE 7860
CMD ["uvicorn", "deepfake_detector.app:app", "--host", "0.0.0.0", "--port", "7860"]
