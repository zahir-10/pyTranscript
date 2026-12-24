# syntax=docker/dockerfile:1.7
#
# GPU image (default):
#   docker build -t voice-api:gpu .
# CPU-only image (smaller, no CUDA):
#   docker build -t voice-api:cpu \
#     --build-arg BASE_IMAGE=ubuntu:24.04 \
#     --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu .
#
# The GPU image also runs on hosts without a GPU: DEVICE=auto falls back to CPU.

ARG BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04
FROM ${BASE_IMAGE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
# Set to true to bake model weights into the image (bigger image, no download at start).
ARG BAKE_MODELS=false

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/models/huggingface

# Ubuntu 24.04 ships Python 3.12. espeak-ng: Kokoro's fallback phonemizer.
# ffmpeg: mp3/opus/aac/flac encoding. libsndfile1: soundfile.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev \
        ffmpeg espeak-ng libsndfile1 \
        curl ca-certificates tini \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv "$VIRTUAL_ENV"

WORKDIR /srv

# torch first, from the matching CUDA/CPU index, so requirements.txt doesn't pull another build.
RUN pip install --upgrade pip setuptools wheel \
    && pip install torch --index-url "${TORCH_INDEX_URL}"

COPY requirements.txt .
RUN pip install -r requirements.txt \
    && python -m spacy download en_core_web_sm

RUN useradd --create-home --uid 10001 voice \
    && mkdir -p /models \
    && chown -R voice:voice /models

COPY --chown=voice:voice app ./app
COPY --chown=voice:voice scripts ./scripts

USER voice

RUN if [ "$BAKE_MODELS" = "true" ]; then \
        DEVICE=cpu REQUIRE_AUTH=false python scripts/download_models.py; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=600s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]
# One worker per container: each worker loads its own copy of the models.
# Scale out with more containers/GPUs behind a load balancer instead.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*", \
     "--timeout-keep-alive", "30", "--ws-ping-interval", "20", "--ws-ping-timeout", "20"]
