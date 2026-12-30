#!/usr/bin/env bash
# IndexTTS-2 (bilibili Model Use License; pulls CC-BY-NC MaskGCT codec). uv-locked, torch 2.8.
source "$(dirname "$0")/_common.sh"
COMMIT=d9e41aac89fd00b3d71497fddb287b7f24613712
begin_env indextts 3.11   # upstream requires-python is <3.12
clone_repo index-tts https://github.com/index-tts/index-tts.git "$COMMIT"
(cd "$SRC" && UV_PROJECT_ENVIRONMENT="$ENV" uv sync --frozen --no-dev --python "$ENV/bin/python")
finish_env "index-tts ${COMMIT:0:7}"
