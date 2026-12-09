#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${DATA_DIR:-/data}"
# Use weights baked into the image if present and the volume cache is empty.
if [ -d /opt/hf/hub ] && [ ! -d "${HF_HOME}/hub" ]; then
  export HF_HOME=/opt/hf
fi
exec python -m uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" \
  --workers 1 --timeout-keep-alive 75 "$@"
