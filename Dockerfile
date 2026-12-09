# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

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
    DATA_DIR=/data \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev build-essential \
        ffmpeg espeak-ng libsndfile1 sox libsox-dev git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
RUN uv venv --seed --python /usr/bin/python3.12 $VIRTUAL_ENV

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" --index-url ${TORCH_INDEX}

COPY requirements.txt /tmp/requirements.txt
# Keep the CUDA torch build: resolve torch from the PyTorch index first.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r /tmp/requirements.txt \
        "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" \
        --extra-index-url ${TORCH_INDEX} --index-strategy unsafe-best-match
# English G2P model for Kokoro (misaki); avoids a download at runtime
RUN python -m spacy download en_core_web_sm

# ---------------------------------------------------------------------------
# Extra engines, each in its own isolated environment under /opt/envs/<name>
# (they pin incompatible torch / transformers versions). Drop names from
# EXTRA_ENGINES to build a smaller image.
# ---------------------------------------------------------------------------
ARG EXTRA_ENGINES="chatterbox indextts cosyvoice f5 piper breezyvoice"
ENV ENVS_DIR=/opt/envs UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_PYTHON_PREFERENCE=only-managed
ARG CHATTERBOX_VERSION=0.1.7
ARG INDEXTTS_REF=main
ARG COSYVOICE_REF=main

# Chatterbox (torch 2.6, MIT)
RUN --mount=type=cache,target=/root/.cache/uv \
    if echo " $EXTRA_ENGINES " | grep -q " chatterbox "; then \
      uv venv --python 3.11 /opt/envs/chatterbox && \
      VIRTUAL_ENV=/opt/envs/chatterbox uv pip install "chatterbox-tts==${CHATTERBOX_VERSION}" ; \
    fi

# F5-TTS (torch 2.8 cu128; weights CC-BY-NC)
RUN --mount=type=cache,target=/root/.cache/uv \
    if echo " $EXTRA_ENGINES " | grep -q " f5 "; then \
      uv venv --python 3.11 /opt/envs/f5 && \
      VIRTUAL_ENV=/opt/envs/f5 uv pip install f5-tts "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" \
        --extra-index-url ${TORCH_INDEX} --index-strategy unsafe-best-match ; \
    fi

# Piper (ONNX on CPU, GPL-3.0)
RUN --mount=type=cache,target=/root/.cache/uv \
    if echo " $EXTRA_ENGINES " | grep -q " piper "; then \
      uv venv --python 3.12 /opt/envs/piper && \
      VIRTUAL_ENV=/opt/envs/piper uv pip install piper-tts numpy ; \
    fi

# IndexTTS-2 (uv-locked project, torch 2.8; bilibili model license)
RUN --mount=type=cache,target=/root/.cache/uv \
    if echo " $EXTRA_ENGINES " | grep -q " indextts "; then \
      git clone https://github.com/index-tts/index-tts.git /opt/src/index-tts && \
      cd /opt/src/index-tts && git checkout ${INDEXTTS_REF} && \
      UV_PROJECT_ENVIRONMENT=/opt/envs/indextts uv sync --frozen --no-dev ; \
    fi

# CosyVoice 3 (torch 2.3.1; trimmed requirements: no deepspeed / tensorrt / gradio / web server)
RUN --mount=type=cache,target=/root/.cache/uv \
    if echo " $EXTRA_ENGINES " | grep -q " cosyvoice "; then \
      git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git /opt/src/CosyVoice && \
      cd /opt/src/CosyVoice && git checkout ${COSYVOICE_REF} && git submodule update --init --recursive && \
      grep -vE '^(deepspeed|tensorrt|gradio|fastapi|uvicorn|grpcio|tensorboard)' requirements.txt > /tmp/cv-req.txt && \
      echo "setuptools<70" > /tmp/cv-build-constraints.txt && \
      uv venv --python 3.10 /opt/envs/cosyvoice && \
      VIRTUAL_ENV=/opt/envs/cosyvoice uv pip install -r /tmp/cv-req.txt --index-strategy unsafe-best-match \
        --build-constraint /tmp/cv-build-constraints.txt ; \
    fi

# BreezyVoice / "Breeze TTS" (MediaTek Research, zh-TW, CosyVoice-based; torch 2.3.1 cu118)
RUN --mount=type=cache,target=/root/.cache/uv \
    if echo " $EXTRA_ENGINES " | grep -q " breezyvoice "; then \
      git clone --recursive https://github.com/mtkresearch/BreezyVoice.git /opt/src/BreezyVoice && \
      cd /opt/src/BreezyVoice && git submodule update --init --recursive && \
      grep -vE '^(deepspeed|gradio|fastapi|grpcio|tensorboard|https://www.modelscope.cn)' requirements.txt \
        > /tmp/bv-req.txt && \
      echo "setuptools<70" > /tmp/bv-build-constraints.txt && \
      uv venv --python 3.10 /opt/envs/breezyvoice && \
      VIRTUAL_ENV=/opt/envs/breezyvoice uv pip install -r /tmp/bv-req.txt "transformers>=4.40,<4.50" \
        --index-strategy unsafe-best-match --build-constraint /tmp/bv-build-constraints.txt ; \
    fi

WORKDIR /srv
COPY app ./app
COPY workers ./workers
COPY scripts ./scripts
RUN sed -i 's/\r$//' scripts/entrypoint.sh && chmod +x scripts/entrypoint.sh

RUN if [ "$PRELOAD_WEIGHTS" = "1" ]; then \
        HF_HOME=/opt/hf QWEN_MODEL_SIZE=${QWEN_MODEL_SIZE} python scripts/download_models.py; \
    fi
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
