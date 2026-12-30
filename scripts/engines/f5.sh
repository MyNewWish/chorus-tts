#!/usr/bin/env bash
# F5-TTS (code MIT, weights CC-BY-NC-4.0). torch 2.8 cu128.
source "$(dirname "$0")/_common.sh"
VERSION=1.2.0
begin_env f5 3.12
# numba floor: see requirements.txt
uv pip install "f5-tts==${VERSION}" "numba>=0.61" "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" \
  --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match
finish_env "f5-tts ${VERSION}"
