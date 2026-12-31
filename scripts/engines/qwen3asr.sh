#!/usr/bin/env bash
# Qwen3-ASR (Apache-2.0). Not in the core env: qwen-asr and qwen-tts pin different transformers versions.
source "$(dirname "$0")/_common.sh"
QWEN_ASR=0.0.6
begin_env qwen3asr 3.12
# gradio and flask only serve the package's own demos.
{ echo "$NO_TRITON"; echo 'gradio ; sys_platform == "never"'; echo 'flask ; sys_platform == "never"'; } > "$ENV/overrides.txt"
# numba: see core.sh.
uv pip install "qwen-asr==${QWEN_ASR}" "numba>=0.61" "torch==${TORCH_VERSION}" --override "$ENV/overrides.txt" \
  --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match
finish_env "qwen-asr ${QWEN_ASR}"
