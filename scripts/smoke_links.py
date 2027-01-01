"""Smoke test for transcribing from a link (the yt-dlp add-on).

usage: python scripts/smoke_links.py [base_url] [engine]
Installs, updates and removes the add-on, and downloads from YouTube, so it needs the internet. Needs the ASR
engine (default: qwen3-asr) and httpx.
"""
from __future__ import annotations

import json
import os
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
ENG = sys.argv[2] if len(sys.argv) > 2 else "qwen3-asr"
KEY = os.getenv("API_KEY")
c = httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {KEY}"} if KEY else {}, timeout=1800)
PATH, ADDON = "/v1/audio/transcriptions", "/admin/yt-dlp"
ZOO = "https://www.youtube.com/watch?v=jNQXAC9IVRw"      # "Me at the zoo", 19 seconds


def job(method: str) -> dict:
    r = c.request(method, ADDON)
    assert r.status_code == 200, r.text
    j = r.json()
    while j["status"] == "running":
        time.sleep(0.5)
        j = c.get(f"/admin/jobs/{j['id']}").json()
    assert j["status"] == "succeeded", "\n".join(j["log"][-30:])
    return c.get(ADDON).json()


def link(url: str, **form) -> httpx.Response:
    return c.post(PATH, data={"url": url, "model": ENG, **form})


def rejected(url: str, *parts: str) -> None:
    r = link(url)
    assert r.status_code == 400 and all(p in r.text for p in parts), (url, r.status_code, r.text[:400])


def mcp(**arguments) -> dict:
    return c.post("/mcp", headers={"Accept": "application/json, text/event-stream"}, json={
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "transcribe", "arguments": arguments}}).json()["result"]


if c.get(ADDON).json()["installed"]:
    job("DELETE")
rejected(ZOO, "yt-dlp", "/ui")
print("ok without the add-on, the error says how to install it")
state = job("POST")
assert state["installed"] and state["version"], state
assert job("POST")["version"] == state["version"], "updating to the same version"
print("ok install and update:", state["version"])

r = link(ZOO)
assert r.status_code == 200 and "elephants" in r.json()["text"].lower() and 15 < r.json()["duration"] < 25, r.text
print("ok video link:", r.json())
r = link(ZOO, response_format="text")
assert r.status_code == 200 and "elephants" in r.text.lower(), r.text
out = mcp(url=ZOO)
assert "elephants" in json.loads(out["content"][0]["text"])["text"].lower(), out
print("ok text format, and MCP")

private = "private address"
for url in ("http://localhost:8000/health", "http://127.0.0.1:8000/files/x.mp3", "http://10.0.0.1/a.mp3", "http://[::1]:8000/",
            "http://169.254.169.254/latest/meta-data/", "http://2130706433:8000/", "http://host.docker.internal/a.mp3",
            "http://127.0.0.1.nip.io:8000/health"):       # a public name for a local address
    rejected(url, private)
print("ok local and private addresses are blocked, also behind a public name")
for url in ("file:///etc/passwd", "ytsearch:cats", "--version", "-J", "https://", "ftp://example.com/a.mp3"):
    rejected(url, "http")
rejected("https://www.youtube.com/@TED", "playlist")
rejected("https://www.youtube.com/watch?v=aaaaaaaaaaa", "unavailable")
r = c.post(PATH, data={"model": ENG})
assert r.status_code == 400 and "url" in r.text, r.text
r = c.post(PATH, data={"model": ENG, "url": ZOO}, files={"file": ("a.wav", b"x")})
assert r.status_code == 400 and "url" in r.text, r.text
print("ok clear errors")

assert not job("DELETE")["installed"]
rejected(ZOO, "/ui")
print("ok uninstall")
job("POST")
print("ALL OK")
