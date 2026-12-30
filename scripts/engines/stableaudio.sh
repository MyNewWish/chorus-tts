#!/usr/bin/env bash
# Stable Audio 3 Small-SFX and Stable Audio Open 1.0 (code MIT / Apache-2.0, weights Stability AI
# Community License) share this env. torch 2.8 cu128.
source "$(dirname "$0")/_common.sh"
COMMIT=4007b6f2987bcb760626c2b4ae3e3541753984e9
DIFFUSERS=0.44.0
begin_env stableaudio 3.12
# stable-audio-3 pins torch 2.7.1; use the version the other envs use.
cat > "$ENV/overrides.txt" <<EOF
torch==${TORCH_VERSION}
torchaudio==${TORCH_VERSION}
$NO_TRITON
EOF
uv pip install "stable-audio-3 @ git+https://github.com/Stability-AI/stable-audio-3@${COMMIT}" \
  "diffusers==${DIFFUSERS}" accelerate torchsde sentencepiece protobuf \
  --override "$ENV/overrides.txt" --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match
finish_env "stable-audio-3 ${COMMIT:0:7}, diffusers ${DIFFUSERS}"
