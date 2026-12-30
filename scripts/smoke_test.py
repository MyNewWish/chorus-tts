"""End-to-end smoke test against a running server.

usage: python scripts/smoke_test.py [base_url] [out_dir]
Needs Qwen3-TTS and Kokoro installed. Requires only httpx. Exercises: OpenAI speech (3 engines), clone
(ad hoc + saved voice), batch (json + zip + several models), leaving the GPU afterwards, and the MCP
endpoint (initialize, tools/list, tools/call).
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
KEY = os.getenv("API_KEY")
os.makedirs(OUT, exist_ok=True)
H = {"Authorization": f"Bearer {KEY}"} if KEY else {}
c = httpx.Client(base_url=BASE, headers=H, timeout=600)


def speech(name: str, **body) -> bytes:
    t = time.time()
    r = c.post("/v1/audio/speech", json=body)
    assert r.status_code == 200, (name, r.status_code, r.text[:500])
    ext = body.get("response_format", "mp3")
    with open(f"{OUT}/{name}.{ext}", "wb") as f:
        f.write(r.content)
    print(f"ok {name:22s} engine={r.headers.get('x-tts-engine')} dur={r.headers.get('x-audio-duration')}s "
          f"in {time.time() - t:.2f}s ({len(r.content)} bytes)")
    return r.content


print(c.get("/health").json())
speech("qwen_ryan", model="tts-1", voice="Ryan", input="Hello! This is Qwen three TTS running on your GPU.")
speech("qwen_vivian_instr", model="qwen3-tts", voice="Vivian", input="I cannot believe we actually won!",
       instructions="very excited and happy", language="en")
speech("qwen_zh", model="qwen3-tts", voice="Vivian", input="你好，欢迎使用本地语音合成服务。", response_format="wav")
speech("kokoro", model="kokoro", voice="af_heart", input="Kokoro is small and very fast.")
speech("openai_alias_kokoro", model="tts-1", voice="am_onyx", input="Auto routed to Kokoro by voice name.")
speech("edge", model="edge-tts", voice="en-US-AriaNeural", input="Hello from Edge TTS.", speed=1.2)

# --- voice cloning: use a Qwen3 clip as the reference
ref = speech("ref_clip", model="qwen3-tts", voice="Aiden", response_format="wav",
             input="The quick brown fox jumps over the lazy dog near the river bank.")
ref_text = "The quick brown fox jumps over the lazy dog near the river bank."
speech("clone_adhoc", model="tts-1", input="Now I am speaking with a cloned voice.",
       reference_audio=base64.b64encode(ref).decode(), reference_text=ref_text)
r = c.post("/v1/audio/voices", data={"name": "testvoice", "reference_text": ref_text, "language": "en",
                                     "overwrite": "true"}, files={"audio": ("ref.wav", ref, "audio/wav")})
assert r.status_code == 200, r.text
speech("clone_saved", model="tts-1", voice="testvoice", input="Saved voices can be reused by name.")
r = c.post("/v1/audio/speech/clone", data={"input": "Multipart clone works too.", "reference_text": ref_text},
           files={"reference_audio": ("ref.wav", ref, "audio/wav")})
assert r.status_code == 200, r.text
print("ok multipart clone")

# --- batch
items = [{"id": f"q{i}", "model": "qwen3-tts", "input": f"Batch sentence number {i}.", "voice": v}
         for i, v in enumerate(["Ryan", "Vivian", "Serena", "Aiden", "testvoice", "testvoice"])]
items += [{"id": "bad", "model": "qwen3-tts", "voice": "testvoice", "input": "should fail",
           "reference_audio": "data:audio/wav;base64,AAAA"}]
t = time.time()
r = c.post("/v1/audio/speech/batch", json={"items": items, "output": "json"})
assert r.status_code == 200, r.text
res = r.json()["results"]
print(f"batch json: {len(res)} items in {time.time() - t:.2f}s ->",
      [(x["id"], x["ok"], x.get("engine")) for x in res])
assert sum(x["ok"] for x in res) == len(items) - 1 and not res[-1]["ok"]
r = c.post("/v1/audio/speech/batch", json={"items": items[:3], "output": "zip"})
assert r.status_code == 200 and r.content[:2] == b"PK"
open(f"{OUT}/batch.zip", "wb").write(r.content)
print("ok batch zip")
r = c.post("/v1/audio/speech/batch", json={"items": [
    {"model": "kokoro", "voice": "bf_emma", "input": "Kokoro in a batch."},
    {"model": "kokoro", "voice": "am_adam", "input": "Another Kokoro line."}]})
assert r.status_code == 200 and all(x["ok"] for x in r.json()["results"]), r.text
print("ok kokoro batch")
want = ["qwen3", "kokoro", "edge", "qwen3", "kokoro"]
mixed = {"qwen3": ("qwen3-tts", "Ryan"), "kokoro": ("kokoro", "af_heart"), "edge": ("edge-tts", "en-GB-SoniaNeural")}
r = c.post("/v1/audio/speech/batch", json={"items": [
    {"id": f"m{i}", "model": mixed[e][0], "voice": mixed[e][1], "input": f"Mixed batch, line {i}."}
    for i, e in enumerate(want)]})
res = r.json()["results"]
assert [x.get("engine") for x in res] == want and [x["id"] for x in res] == [f"m{i}" for i in range(5)], res
print("ok mixed-model batch, results in the original order")
r = c.post("/v1/audio/speech", json={"model": "stable-audio-open", "input": "x"})
assert r.status_code == 400, (r.status_code, r.text)
r = c.post("/v1/audio/sound-effects", json={"model": "kokoro", "prompt": "x"})
assert r.status_code == 400 and "speech" in r.text, (r.status_code, r.text)
print("ok speech and sound models are kept apart")
if os.getenv("GPU_IDLE_SECONDS", "0") == "0":
    for _ in range(20):
        busy = [e["name"] for e in c.get("/admin/engines").json()["data"] if e["on_gpu"]]
        if not busy:
            break
        time.sleep(1)
    assert not busy, f"still on the GPU: {busy}"
    print("ok the GPU is free again")

# --- MCP (Streamable HTTP, JSON-RPC)
mh = {**H, "Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def rpc(method: str, params: dict | None = None, i: int = 1) -> dict:
    r = c.post("/mcp", headers=mh, json={"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}})
    assert r.status_code == 200, (method, r.status_code, r.text[:500])
    return r.json()


init = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "smoke", "version": "0"}})
print("mcp server:", init["result"]["serverInfo"])
tools = [t["name"] for t in rpc("tools/list", i=2)["result"]["tools"]]
print("mcp tools:", tools)
out = rpc("tools/call", {"name": "text_to_speech",
                         "arguments": {"text": "Hello from MCP.", "voice": "Ryan"}}, i=3)["result"]
kinds = [b["type"] for b in out["content"]]
assert "audio" in kinds, out
print("mcp text_to_speech:", json.loads(out["content"][0]["text"]))
out = rpc("tools/call", {"name": "batch_text_to_speech", "arguments": {
    "items": [{"text": "one", "voice": "Ryan"}, {"text": "two", "voice": "Vivian"}]}}, i=4)
print("mcp batch:", out["result"]["content"][0]["text"])
print("ALL OK")
