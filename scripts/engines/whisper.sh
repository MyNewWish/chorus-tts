#!/usr/bin/env bash
# Whisper (MIT), run by faster-whisper (MIT). No torch; of CUDA it needs only cuBLAS.
source "$(dirname "$0")/_common.sh"
FASTER_WHISPER=1.2.1
begin_env whisper 3.12
uv pip install "faster-whisper==${FASTER_WHISPER}" "ctranslate2==4.9.5" "onnxruntime==1.32.0" "numpy==2.6.0" \
  "soundfile==0.14.0" "nvidia-cublas-cu12==12.9.3.13"
finish_env "faster-whisper ${FASTER_WHISPER}"
