#!/usr/bin/env bash
# BreezyVoice / MediaTek "Breeze" TTS (Apache-2.0, zh-TW). torch 2.3.1 cu118.
source "$(dirname "$0")/_common.sh"
COMMIT=d592c9d3e8927a0f53f68616387060dcd32a05ea
begin_env breezyvoice 3.12
clone_repo BreezyVoice https://github.com/mtkresearch/BreezyVoice.git "$COMMIT"
grep -vE '^(deepspeed|gradio|fastapi|grpcio|tensorboard|https://www.modelscope.cn)' "$SRC/requirements.txt" > "$ENV/requirements.chorus.txt"
echo "setuptools<70" > "$ENV/build-constraints.txt"
# g2pw pulls in the CPU onnxruntime, which overwrites files of onnxruntime-gpu (same module) and
# breaks its import. The pinned onnxruntime-gpu 1.16.0 and pynini 2.1.5 (via WeTextProcessing)
# have no Python 3.12 wheels.
cat > "$ENV/overrides.txt" <<'EOF'
onnxruntime ; sys_platform == "never"
onnxruntime-gpu==1.18.0
pynini==2.1.6
EOF
# pyarrow: newer versions need NumPy 2; 18.1.0 is what CosyVoice pins.
# HyperPyYAML 1.2.2 crashes with ruamel.yaml 0.19 ("Loader has no attribute max_depth")
uv pip install -r "$ENV/requirements.chorus.txt" "transformers>=4.40,<4.50" "ruamel.yaml<0.19" "pyarrow==18.1.0" \
  --index-strategy unsafe-best-match --override "$ENV/overrides.txt" --build-constraint "$ENV/build-constraints.txt"
finish_env "BreezyVoice ${COMMIT:0:7}"
