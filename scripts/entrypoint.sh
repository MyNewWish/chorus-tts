#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${DATA_DIR:-/data}"
exec python -m uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" \
  --workers 1 --timeout-keep-alive 75 "$@"
