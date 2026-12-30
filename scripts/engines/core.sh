#!/usr/bin/env bash
# Qwen3-TTS and Kokoro (both Apache-2.0) share this env. torch 2.8 cu128.
source "$(dirname "$0")/_common.sh"
QWEN_TTS=0.1.1
KOKORO=0.9.4
begin_env core 3.12
echo "$NO_TRITON" > "$ENV/overrides.txt"
# numba: without a floor, a NumPy newer than numba supports makes uv fall back to a numba from 2021
# that does not install on Python 3.12. en_core_web_sm: English G2P for Kokoro (misaki).
uv pip install "qwen-tts==${QWEN_TTS}" "kokoro==${KOKORO}" "misaki[en,ja,zh]==0.9.4" "numba>=0.61" soundfile \
  "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \
  "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" --override "$ENV/overrides.txt" \
  --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match
finish_env "qwen-tts ${QWEN_TTS}, kokoro ${KOKORO}"
