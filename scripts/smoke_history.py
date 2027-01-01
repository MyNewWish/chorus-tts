"""Smoke test for the history of what was created, and for deleting it.

usage: python scripts/smoke_history.py [base_url]
Needs Kokoro and qwen3-asr installed, and httpx. Deletes all generated files and the history of the server.
"""
from __future__ import annotations

import json
import os
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
KEY = os.getenv("API_KEY")
c = httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {KEY}"} if KEY else {}, timeout=600)
LONG = "This sentence makes the text long. " * 12


def mcp(name: str, **arguments) -> list[dict]:
    r = c.post("/mcp", headers={"Accept": "application/json, text/event-stream"}, json={
        "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}})
    return r.json()["result"]["content"]


def history(**params) -> dict:
    r = c.get("/admin/history", params=params)
    assert r.status_code == 200, r.text
    return r.json()


assert c.delete("/admin/history").status_code == 200
h = history()
assert h["enabled"] and not h["data"] and not h["counts"] and h["files"]["audio"] == {"files": 0, "bytes": 0}, h

wav = c.post("/v1/audio/speech", json={"model": "kokoro", "input": "Made over the API.", "response_format": "wav"}).content
made = json.loads(mcp("text_to_speech", text=LONG, model="kokoro", include_audio=False)[0]["text"])
batch = json.loads(mcp("batch_text_to_speech", items=[{"text": "One.", "model": "kokoro"}, {"text": " ", "model": "kokoro"}],
                       include_audio=False)[0]["text"])
assert [b["ok"] for b in batch] == [True, False], batch
assert c.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav)}).status_code == 200
assert c.post("/v1/audio/speech", json={"model": "no-such-model", "input": "Wrong."}).status_code == 400

h = history()
got = [(e["kind"], e["source"], bool(e["url"]), bool(e["error"])) for e in reversed(h["data"])]
assert got == [("speech", "api", False, False), ("speech", "mcp", True, False), ("speech", "mcp", True, False),
               ("speech", "mcp", False, True), ("transcript", "api", False, False), ("speech", "api", False, True)], got
assert h["counts"] == {"speech": 5, "transcript": 1} and h["files"]["audio"]["files"] == 2 and h["files"]["audio"]["bytes"] > 0, h
assert "api" in h["data"][1]["text"].lower(), "the transcript"
long = h["data"][4]
assert long["cut"] and len(long["text"]) == 300 and c.get(f"/admin/history/{long['id']}").json()["text"] == LONG, long
assert made["url"].endswith(long["url"]) and c.get(long["url"]).status_code == 200
print("ok what MCP and the API created, and what failed")

assert [e["kind"] for e in history(kind="transcript")["data"]] == ["transcript"]
pages = [[e["id"] for e in history(limit=4, page=n)["data"]] for n in (1, 2, 3)]
assert [len(p) for p in pages] == [4, 2, 0] and sum(pages, []) == [e["id"] for e in h["data"]], pages
assert c.get("/admin/history", params={"kind": "x"}).status_code == 422
print("ok filter and pages")

job = c.post("/admin/engines/kokoro/verify").json()
while job["status"] == "running":
    job = c.get(f"/admin/jobs/{job['id']}").json()
assert job["status"] == "succeeded" and len(history()["data"]) == 6, "tests are not listed"
assert c.delete("/admin/jobs").json()["jobs"] >= 1 and not c.get("/admin/jobs").json()["data"]
assert c.delete(f"/admin/history/{long['id']}").status_code == 200
assert c.get(long["url"]).status_code == 404 and c.get(f"/admin/history/{long['id']}").status_code == 404
assert c.delete("/admin/history").json()["files"] == 2       # the other MCP clip, and the one of the test
h = history()
assert not h["data"] and not h["files"]["audio"]["files"], h
print("ok delete one entry, the job logs, and everything")
print("ALL OK")
