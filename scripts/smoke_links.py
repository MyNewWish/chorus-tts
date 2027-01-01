"""Smoke test for links: to text, and to a video file (the yt-dlp add-on).

usage: python scripts/smoke_links.py [base_url] [engine]
Installs, updates and removes the add-on, and downloads from YouTube, so it needs the internet. Needs the ASR
engine (default: qwen3-asr), httpx and ffprobe.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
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


def video(url: str) -> httpx.Response:
    return c.post("/v1/video/downloads", data={"url": url})


def rpc(method: str, **params) -> dict:
    return c.post("/mcp", headers={"Accept": "application/json, text/event-stream"}, json={
        "jsonrpc": "2.0", "id": 1, "method": method, "params": params}).json()["result"]


def has_video_tool() -> bool:
    return "download_video" in [t["name"] for t in rpc("tools/list")["tools"]]


if c.get(ADDON).json()["installed"]:
    job("DELETE")
rejected(ZOO, "yt-dlp", "/ui")
assert video(ZOO).status_code == 400 and not has_video_tool()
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
out = rpc("tools/call", name="transcribe", arguments={"url": ZOO})
assert "elephants" in json.loads(out["content"][0]["text"])["text"].lower(), out
print("ok text format, and MCP")

r = video(ZOO)
assert r.status_code == 200, r.text
v = r.json()
data = c.get("/files/" + v["url"].rsplit("/", 1)[-1])
assert len(data.content) == v["bytes"] and data.headers["content-type"] == "video/mp4" and "zoo" in v["title"].lower(), v
with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
    f.write(data.content)
    f.flush()
    p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", f.name],
                                  capture_output=True, check=True).stdout)["streams"]
assert sorted(s["codec_type"] for s in p) == ["audio", "video"] and all(15 < float(s["duration"]) < 25 for s in p), p
assert has_video_tool()
out = rpc("tools/call", name="download_video", arguments={"url": ZOO})
assert json.loads(out["content"][0]["text"])["url"].endswith(".mp4"), out
for own in (v["url"], "http://example.com/files/" + v["url"].rsplit("/", 1)[-1]):     # whatever address clients use
    r = link(own)
    assert r.status_code == 200 and "elephants" in r.json()["text"].lower(), r.text
    out = rpc("tools/call", name="transcribe", arguments={"audio": own})
    assert "elephants" in out["content"][0]["text"].lower(), out
assert c.get("/files/" + v["url"].rsplit("/", 1)[-1]).status_code == 200, "transcribing must not delete the file"
r = link("/files/" + "0" * 32 + ".mp4")
assert r.status_code == 400 and "no longer" in r.text, r.text
print("ok text of a file that is already on the server")
r = video("http://127.0.0.1:8000/files/x.mp4")
assert r.status_code == 400 and "private address" in r.text, r.text
print("ok video file, and MCP:", v, [s["codec_name"] for s in p])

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

try:
    assert c.post(ADDON + "/enabled", json={"enabled": False}).status_code == 200 and not c.get(ADDON).json()["enabled"]
    rejected(ZOO, "disabled")
    r = video(ZOO)
    assert r.status_code == 400 and "disabled" in r.text and not has_video_tool(), r.text
    assert link(v["url"]).status_code == 200, "files on the server do not need the add-on"
finally:
    c.post(ADDON + "/enabled", json={"enabled": True})
assert has_video_tool()
print("ok disable and enable")

assert not job("DELETE")["installed"]
rejected(ZOO, "/ui")
print("ok uninstall")
job("POST")
print("ALL OK")
