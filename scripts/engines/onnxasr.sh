#!/usr/bin/env bash
# Speech-to-text models for the CPU, run by onnx-asr (MIT). No torch.
source "$(dirname "$0")/_common.sh"
ONNX_ASR=0.14.0
begin_env onnxasr 3.12
uv pip install "onnx-asr[hub]==${ONNX_ASR}" "onnxruntime==1.32.0" "numpy==2.6.0" "soundfile==0.14.0"
finish_env "onnx-asr ${ONNX_ASR}"
