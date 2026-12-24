# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG BAKE_MODELS=false
ARG BAKE_STT_MODEL=small
ARG BAKE_TTS_LANGUAGES=a

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/models/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev \
        ffmpeg espeak-ng libsndfile1 \
        curl ca-certificates tini \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv "$VIRTUAL_ENV"

WORKDIR /srv

RUN pip install --upgrade pip setuptools wheel \
    && pip install "torch>=2.6,<2.8" --index-url "${TORCH_INDEX_URL}"

COPY requirements.txt .

RUN pip install -r requirements.txt \
    && python -m spacy download en_core_web_sm

RUN useradd --create-home --uid 10001 --gid voice voice \
    && mkdir -p /models \
    && chown -R voice:voice /models

COPY --chown=voice:voice app ./app
COPY --chown=voice:voice scripts ./scripts

USER voice

RUN if [ "$BAKE_MODELS" = "true" ]; then \
        DEVICE=cpu STT_MODEL="$BAKE_STT_MODEL" TTS_LANGUAGES="$BAKE_TTS_LANGUAGES" REQUIRE_AUTH=false python scripts/download_models.py; \
    fi

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=10s --start-period=600s --retries=3 \
    CMD sh -c 'curl -fsS "http://127.0.0.1:${PORT:-10000}/health" || exit 1'

ENTRYPOINT ["/usr/bin/tini", "--"]

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --proxy-headers --forwarded-allow-ips '*' --timeout-keep-alive 30 --ws-ping-interval 20 --ws-ping-timeout 20"]
