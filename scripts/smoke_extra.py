"""Smoke test for the add-on engines.

usage: python scripts/smoke_extra.py [base_url] [out_dir] [engine ...]
For each engine: preset/default voice, voice clone from a Qwen3-generated clip (if supported),
and a 2-item batch. Sound engines (stable-audio-3-sfx, stable-audio-open): one clip, the same seed
twice, and a batch. They are not in the default list, because their models need a Hugging Face login.
Voice clips need Qwen3-TTS installed. First use of an engine downloads its weights, so this can take a while.
"""
from __future__ import annotations

import base64
import io
import os
import sys
import time
import wave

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


SOUND = {"stable-audio-3-sfx", "stable-audio-open"}


def post(name: str, body: dict, path: str = "/v1/audio/speech") -> bytes:
    t = time.time()
    r = c.post(path, json=body)
    ok = r.status_code == 200
    print(f"{'ok ' if ok else 'ERR'} {name:28s} {time.time() - t:7.1f}s "
          + (f"dur={r.headers.get('x-audio-duration')}s" if ok else r.text[:400]), flush=True)
    if ok:
        open(f"{OUT}/{name}.{body.get('response_format', 'mp3')}", "wb").write(r.content)
    return r.content if ok else b""


def check(name: str, ok: bool, detail: object = "") -> int:
    print(f"{'ok ' if ok else 'ERR'} {name:28s} {'' if ok else detail}", flush=True)
    return not ok


def sound(eng: str) -> int:
    path, bad = "/v1/audio/sound-effects", 0
    body = {"model": eng, "prompt": "glass shattering on a stone floor", "duration": 4, "seed": 7,
            "response_format": "wav"}
    a, b = post(f"{eng}_a", body, path), post(f"{eng}_b", body, path)
    bad += check(f"{eng}_same_seed", bool(a) and a == b, "the same seed gave a different clip")
    with wave.open(io.BytesIO(a)) as w:
        seconds = w.getnframes() / w.getframerate()
        bad += check(f"{eng}_stereo_4s", w.getnchannels() == 2 and abs(seconds - 4) < 0.1, (w.getparams(), seconds))
    r = c.post(path, json={**body, "duration": 500})
    bad += check(f"{eng}_too_long", r.status_code == 400 and "at most" in r.text, r.text)
    items = [{"id": "rain", "model": eng, "prompt": "heavy rain on a tin roof", "duration": 6, "seed": 1},
             {"id": "long", "model": eng, "prompt": "wind", "duration": 500},
             {"id": "dog", "model": eng, "prompt": "a dog barking twice", "duration": 3, "negative_prompt": "music"}]
    t = time.time()
    res = c.post(path + "/batch", json={"items": items}).json().get("results", [])
    print(f"    batch of 3 in {time.time() - t:.1f}s", [(x["id"], x["ok"], x.get("duration")) for x in res])
    for x in res:
        if x["ok"]:
            open(f"{OUT}/{eng}_batch_{x['id']}.mp3", "wb").write(base64.b64decode(x["audio_base64"]))
    return bad + check(f"{eng}_batch", [(x["id"], x["ok"]) for x in res] == [
        ("rain", True), ("long", False), ("dog", True)], res)


ref_b64 = ""
if CLONE & set(ENGINES):
    ref_b64 = base64.b64encode(c.post("/v1/audio/speech", json={
        "model": "qwen3-tts", "voice": "Aiden", "input": REF_TEXT, "response_format": "wav"}).content).decode()
failures = 0
for eng in ENGINES:
    print(f"--- {eng}")
    if eng in SOUND:
        failures += sound(eng)
        continue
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
