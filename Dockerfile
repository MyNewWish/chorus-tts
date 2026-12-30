# syntax=docker/dockerfile:1.7
# Plain Ubuntu, not nvidia/cuda: the torch wheels bring their own CUDA and cuDNN libraries, and
# the NVIDIA container runtime injects the driver. A CUDA base would ship them twice (+2.8 GB).
FROM ubuntu:24.04

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
ARG TORCH_VERSION=2.8.0
# Set to 1 to bake model weights into the image (bigger image, no download on first start)
ARG PRELOAD_WEIGHTS=0
ARG QWEN_MODEL_SIZE=1.7B

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/data/hf \
    HF_XET_HIGH_PERFORMANCE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    DATA_DIR=/data \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev build-essential \
        ffmpeg espeak-ng libsndfile1 sox libsox-dev git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
RUN uv venv --seed --python /usr/bin/python3.12 $VIRTUAL_ENV

COPY uv-overrides.txt /tmp/uv-overrides.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --override /tmp/uv-overrides.txt "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" --index-url ${TORCH_INDEX}

COPY requirements.txt /tmp/requirements.txt
# Keep the CUDA torch build: resolve torch from the PyTorch index first.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --override /tmp/uv-overrides.txt -r /tmp/requirements.txt \
        "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" \
        --extra-index-url ${TORCH_INDEX} --index-strategy unsafe-best-match
# English G2P model for Kokoro (misaki); avoids a download at runtime
RUN python -m spacy download en_core_web_sm

# ---------------------------------------------------------------------------
# Add-on engines (Chatterbox, IndexTTS-2, CosyVoice 3, F5-TTS, Piper, BreezyVoice).
# By default NONE are baked in: install them at runtime from the /ui engine manager,
# which runs the same recipes into the /data volume. To bake some or all into the
# image (offline / air-gapped deployments), list them in EXTRA_ENGINES, e.g.
#   --build-arg EXTRA_ENGINES="chatterbox indextts cosyvoice f5 piper breezyvoice"
# ---------------------------------------------------------------------------
ARG EXTRA_ENGINES=""
ENV ENVS_DIR=/opt/envs UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_PYTHON_PREFERENCE=only-managed
COPY scripts/engines /srv/scripts/engines
RUN --mount=type=cache,target=/root/.cache/uv \
    for e in $EXTRA_ENGINES; do \
      echo "=== baking engine: $e" && \
      ENVS_DIR=/opt/envs SRC_DIR=/opt/src bash /srv/scripts/engines/$e.sh || exit 1; \
    done

WORKDIR /srv
COPY app ./app
COPY workers ./workers
COPY scripts ./scripts
RUN sed -i 's/\r$//' scripts/entrypoint.sh && chmod +x scripts/entrypoint.sh

RUN if [ "$PRELOAD_WEIGHTS" = "1" ]; then \
        HF_HOME=/opt/hf QWEN_MODEL_SIZE=${QWEN_MODEL_SIZE} python scripts/download_models.py; \
    fi
# No on-disk Xet chunk cache: it would keep second copies of downloaded weights in /data/hf/xet.
ENV HF_XET_CHUNK_CACHE_SIZE_BYTES=0
EXPOSE 8000
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

ENTRYPOINT ["/srv/scripts/entrypoint.sh"]

# OCI metadata. `source` links the GHCR package to the GitHub repo.
ARG VERSION=dev
ARG REVISION=unknown
LABEL org.opencontainers.image.title="chorus-tts" \
      org.opencontainers.image.description="Many TTS engines, one voice: OpenAI-compatible TTS API + HTTP MCP with voice cloning and batching" \
      org.opencontainers.image.source="https://github.com/MyNewWish/chorus-tts" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"
