# syntax=docker/dockerfile:1.7
# The image holds the server, the /ui engine manager and the tools to install engines. Every local
# engine brings its own PyTorch and CUDA libraries, installed from /ui into /data; the NVIDIA
# container runtime injects the driver.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/data/hf \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_XET_CHUNK_CACHE_SIZE_BYTES=0 \
    HF_HUB_DISABLE_SHARED_BLOBS=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    DATA_DIR=/data \
    UV_LINK_MODE=copy

# build-essential: CosyVoice 3 compiles a package when it is installed from /ui.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv build-essential \
        ffmpeg espeak-ng libsndfile1 sox libsox-dev git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python /usr/bin/python3.12 $VIRTUAL_ENV && uv pip install -r /tmp/requirements.txt

# ---------------------------------------------------------------------------
# Engines, by env name (scripts/engines/<env>.sh).
# By default NONE are baked in: install them at runtime from the /ui engine manager,
# which runs the same recipes into the /data volume. To bake some or all into the
# image (offline / air-gapped deployments), list them in EXTRA_ENGINES, e.g.
#   --build-arg EXTRA_ENGINES="core chatterbox indextts cosyvoice f5 piper breezyvoice stableaudio qwen3asr whisper onnxasr"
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

EXPOSE 8000
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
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
