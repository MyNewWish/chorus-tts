#!/usr/bin/env bash
# BreezyVoice / MediaTek "Breeze" TTS (Apache-2.0, zh-TW). torch 2.3.1 cu118.
source "$(dirname "$0")/_common.sh"
COMMIT=d592c9d3e8927a0f53f68616387060dcd32a05ea
begin_env breezyvoice 3.10
clone_repo BreezyVoice https://github.com/mtkresearch/BreezyVoice.git "$COMMIT"
grep -vE '^(deepspeed|gradio|fastapi|grpcio|tensorboard|https://www.modelscope.cn)' "$SRC/requirements.txt" > "$ENV/requirements.chorus.txt"
echo "setuptools<70" > "$ENV/build-constraints.txt"
# HyperPyYAML 1.2.2 crashes with ruamel.yaml 0.19 ("Loader has no attribute max_depth")
uv pip install -r "$ENV/requirements.chorus.txt" "transformers>=4.40,<4.50" "ruamel.yaml<0.19" \
  --index-strategy unsafe-best-match --build-constraint "$ENV/build-constraints.txt"
finish_env "BreezyVoice ${COMMIT:0:7}"
