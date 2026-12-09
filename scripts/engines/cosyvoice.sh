#!/usr/bin/env bash
# Fun-CosyVoice3 (Apache-2.0). torch 2.3.1; requirements trimmed of deepspeed/tensorrt/gradio/web server.
source "$(dirname "$0")/_common.sh"
COMMIT=074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
begin_env cosyvoice 3.10
clone_repo CosyVoice https://github.com/FunAudioLLM/CosyVoice.git "$COMMIT"
grep -vE '^(deepspeed|tensorrt|gradio|fastapi|uvicorn|grpcio|tensorboard)' "$SRC/requirements.txt" > "$ENV/requirements.chorus.txt"
echo "setuptools<70" > "$ENV/build-constraints.txt"   # openai-whisper 20231117 needs pkg_resources
uv pip install -r "$ENV/requirements.chorus.txt" "ruamel.yaml<0.19" --index-strategy unsafe-best-match \
  --build-constraint "$ENV/build-constraints.txt"
finish_env "CosyVoice ${COMMIT:0:7}"
