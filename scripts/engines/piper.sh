#!/usr/bin/env bash
# Piper (ONNX on CPU, GPL-3.0).
source "$(dirname "$0")/_common.sh"
VERSION=1.9.0
begin_env piper 3.12
uv pip install "piper-tts==${VERSION}" numpy
finish_env "piper-tts ${VERSION}"
