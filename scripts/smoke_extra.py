"""Smoke test for the isolated worker engines.

usage: python scripts/smoke_extra.py [base_url] [out_dir] [engine ...]
For each engine: preset/default voice, voice clone from a Qwen3-generated clip (if supported),
and a 2-item batch. First use of an engine downloads its weights, so this can take a while.
"""
from __future__ import annotations

import base64
import os
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
ENGINES = sys.argv[3:] or ["piper", "chatterbox", "f5", "indextts2", "cosyvoice3", "breezyvoice"]
KEY = os.getenv("API_KEY")
os.makedirs(OUT, exist_ok=True)
c = httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {KEY}"} if KEY else {}, timeout=3600)

TEXT = {
    "piper": "Piper is a light and fast speech engine.",
    "chatterbox": "Chatterbox can clone a voice and exaggerate emotion.",
    "f5": "F5 TTS uses flow matching for zero shot voice cloning.",
    "indextts2": "IndexTTS two offers expressive, emotional speech.",
    "cosyvoice3": "CosyVoice three speaks many languages and Chinese dialects.",
    "breezyvoice": "今天天氣真好，我們一起去台北一零一看看吧。",
}
CLONE = {"chatterbox", "f5", "indextts2", "cosyvoice3", "breezyvoice"}
REF_TEXT = "The quick brown fox jumps over the lazy dog near the river bank."


def post(name: str, body: dict) -> bytes:
    t = time.time()
    r = c.post("/v1/audio/speech", json=body)
    ok = r.status_code == 200
    print(f"{'ok ' if ok else 'ERR'} {name:28s} {time.time() - t:7.1f}s "
          + (f"dur={r.headers.get('x-audio-duration')}s" if ok else r.text[:400]), flush=True)
    if ok:
        open(f"{OUT}/{name}.mp3", "wb").write(r.content)
    return r.content if ok else b""


ref = c.post("/v1/audio/speech", json={"model": "qwen3-tts", "voice": "Aiden", "input": REF_TEXT,
                                         "response_format": "wav"}).content
ref_b64 = base64.b64encode(ref).decode()
failures = 0
for eng in ENGINES:
    print(f"--- {eng}")
    voices = c.get("/v1/audio/voices", params={"engine": eng}).json()["data"]
    print(f"    {len(voices)} voices, e.g. {[v['id'] for v in voices[:4]]}")
    failures += not post(f"{eng}_default", {"model": eng, "input": TEXT[eng]})
    if eng in CLONE:
        failures += not post(f"{eng}_clone", {"model": eng, "input": TEXT[eng], "reference_audio": ref_b64,
                                              "reference_text": REF_TEXT})
    t = time.time()
    r = c.post("/v1/audio/speech/batch", json={"items": [
        {"model": eng, "input": TEXT[eng], "id": "a"}, {"model": eng, "input": TEXT[eng], "id": "b", "speed": 1.2}]})
    res = r.json().get("results", []) if r.status_code == 200 else []
    good = sum(x["ok"] for x in res)
    print(f"{'ok ' if good == 2 else 'ERR'} {eng + '_batch':28s} {time.time() - t:7.1f}s {good}/2 "
          + ("" if good == 2 else str([x.get('error') for x in res] or r.text[:300])), flush=True)
    failures += good != 2
print("FAILURES:", failures)
sys.exit(1 if failures else 0)
