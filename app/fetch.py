"""Download one Hugging Face repo: python -m app.fetch '<snapshot_download arguments as JSON>'

A separate process, because a download running in a thread cannot be cancelled. Exits with 3 when
Hugging Face refuses access; other errors end up on stderr.
"""
import json
import sys

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

try:
    snapshot_download(**json.loads(sys.argv[1]))
except HfHubHTTPError as e:
    if getattr(e.response, "status_code", None) in (401, 403):
        sys.exit(3)
    raise
