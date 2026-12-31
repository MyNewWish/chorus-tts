"""Smoke test for the engine controls behind /ui: disable, enable, uninstall, install, test.

(also: cancelling jobs, clearing files and logs, bad Hugging Face tokens)

usage: python scripts/smoke_admin.py [base_url] [engine]
Uninstalls and reinstalls the engine (default: piper, the smallest), so its license must already be
accepted. Deletes all generated files and job logs: do not run it against a data volume you use. Requires only httpx.
"""
from __future__ import annotations

import json
import os
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
ENG = sys.argv[2] if len(sys.argv) > 2 else "piper"
KEY = os.getenv("API_KEY")
c = httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {KEY}"} if KEY else {}, timeout=600)


def job(method: str, path: str) -> dict:
    r = c.request(method, f"/admin/engines/{ENG}{path}")
    assert r.status_code == 200, r.text
    j = r.json()
    while j["status"] == "running":
        time.sleep(1)
        j = c.get(f"/admin/jobs/{j['id']}").json()
    assert j["status"] == "succeeded", "\n".join(j["log"][-30:])
    return j


def mcp(method: str, **params) -> dict:
    r = c.post("/mcp", headers={"Accept": "application/json, text/event-stream"},
               json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    return r.json()["result"]


def status() -> dict:
    return c.get(f"/admin/engines/{ENG}").json()


def check(exposed: bool, reason: str = "") -> None:
    """The engine must be visible everywhere, or nowhere."""
    models = [m.get("engine") for m in c.get("/v1/models").json()["data"]]
    assert (ENG in models) == exposed, ("/v1/models", models)
    assert (ENG in c.get("/health").json()["engines"]) == exposed, "/health"
    assert (c.get(f"/v1/models/{ENG}").status_code == 200) == exposed, "/v1/models/{id}"
    assert bool(c.get("/v1/audio/voices", params={"engine": ENG}).json()["data"]) == exposed, "voices"
    tools = {t["name"]: t["description"] for t in mcp("tools/list")["tools"]}
    assert not any(p in d for d in tools.values() for p in ("<MODELS>", "<CLONE_MODELS>", "<ENGINES>", "<OPTIONS>"))
    assert (ENG in tools["text_to_speech"]) == exposed, "MCP tool description"
    assert (ENG in mcp("tools/call", name="list_models", arguments={})["content"][0]["text"]) == exposed, "list_models"
    r = c.post("/v1/audio/speech", json={"model": ENG, "input": "Checking the engine controls."})
    assert r.status_code == (200 if exposed else 400), (r.status_code, r.text[:300])
    assert exposed or reason in r.text, r.text
    print(f"ok  {'visible and speaking' if exposed else 'hidden: ' + reason}")


def enabled(value: bool) -> None:
    r = c.post(f"/admin/engines/{ENG}/enabled", json={"enabled": value})
    assert r.status_code == 200, r.text


check(True)
enabled(False)
check(False, "is disabled")
s = status()
assert s["env"]["installed"] and not s["loaded"], "disable must keep the files and stop the worker"
enabled(True)
check(True)
enabled(False)
print("ok  uninstall freed", job("DELETE", "")["result"]["freed_bytes"], "bytes")
s = status()
assert not s["env"]["installed"] and s["weights"]["bytes"] == 0 and s["enabled"], s
check(False, "is not installed")


def cancelled(path: str, after: float) -> dict:
    """Start a job, cancel it, and check that it really ended."""
    j = c.post(f"/admin/engines/{ENG}{path}").json()
    time.sleep(after)
    r = c.post(f"/admin/jobs/{j['id']}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled", r.text
    assert c.post(f"/admin/jobs/{j['id']}/cancel").status_code == 409, "a finished job cannot be cancelled"
    s = status()
    assert s["job"] is None, s
    return s


assert not cancelled("/setup", 1)["env"]["installed"]
print("ok  cancel an install")
job("POST", "/setup")
print("ok  install")
c.post(f"/admin/engines/{ENG}/unload")
cancelled("/verify", 0.3)
for _ in range(20):
    if not status()["loaded"]:
        break
    time.sleep(0.5)
assert not status()["loaded"], "cancelling a test must stop the engine it was loading"
print("ok  cancel a test")
job("POST", "/setup")
print("ok  install again (repair)")
job("POST", "/verify")
check(True)
assert c.get(status()["last_verify"]["url"]).status_code == 200, "the clip of the test"
voices = c.get("/v1/audio/voices", params={"engine": "clone"}).json()["data"]
out = mcp("tools/call", name="text_to_speech", arguments={"text": "Soon gone.", "model": ENG, "include_audio": False})
url = json.loads(out["content"][0]["text"])["url"]
assert c.get(url).status_code == 200, url
cleared = c.post("/admin/clear")
assert cleared.status_code == 200 and cleared.json()["files"] >= 2 and cleared.json()["bytes"] > 0, cleared.text
assert c.get(url).status_code == 404 and c.get("/admin/jobs").json()["data"] == [], "files and job logs must be gone"
assert status()["last_verify"]["url"] is None, "still tested, but there is nothing to play"
assert status()["env"]["installed"] and c.get("/v1/audio/voices", params={"engine": "clone"}).json()["data"] == voices
job_id = c.post(f"/admin/engines/{ENG}/verify").json()["id"]
c.post("/admin/clear")
assert c.get(f"/admin/jobs/{job_id}").status_code == 200, "a running job keeps its log"
while c.get(f"/admin/jobs/{job_id}").json()["status"] == "running":
    time.sleep(0.5)
print("ok  clear generated files and job logs")
for body, status in ((b'{"token": ""}', 400), (b'{"token": "hf_not_a_token"}', 400)):
    r = c.put("/admin/hf-token", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == status and "hf_not" not in r.text, r.text
print("ok  bad Hugging Face tokens are rejected and not echoed")
assert c.delete("/admin/engines/edge").status_code == 400, "built-in engines cannot be uninstalled"
print("ALL OK")
