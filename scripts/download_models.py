"""Pre-download model weights into HF_HOME (used at build time or manually)."""
import os
import sys

from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.config import settings  # noqa: E402

repos = []
if "qwen3" in settings.engines:
    repos += list(settings.qwen_model_ids().values())
if "kokoro" in settings.engines:
    repos.append(settings.kokoro_repo)
for r in repos:
    print("downloading", r, flush=True)
    snapshot_download(r)
