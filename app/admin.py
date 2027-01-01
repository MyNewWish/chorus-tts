"""Admin API used by the /ui engine manager (protected by API_KEY like the rest of the API)."""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, SecretStr

from . import links
from .config import settings
from .engines.worker import WorkerProcessEngine, gpu_memory
from .engines.worker import manager as workers
from .history import KINDS, history
from .manager import (CATALOG, apply_hf_token, consent_given, give_consent, manager, remove_hf_token, revoke_consent,
                      save_hf_token)
from .service import service

router = APIRouter(prefix="/admin", tags=["admin"])
ui_router = APIRouter()
STATIC = Path(__file__).parent / "static"


def _entry(name: str):
    if name not in CATALOG:
        raise HTTPException(404, f"unknown engine '{name}'. Known: {list(CATALOG)}")
    return CATALOG[name]


def _addon(name: str):
    if _entry(name).kind != "worker":
        raise HTTPException(400, f"{name} is built into the image; it cannot be installed or uninstalled")


def _guard() -> None:
    if not settings.admin_enabled:
        raise HTTPException(403, "admin API disabled (ADMIN_ENABLED=false)")


def _start(name: str, action: str, fn):
    _guard()
    try:
        return manager.start(name, action, fn).as_dict()
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e


@router.get("/system")
async def system():
    info: dict = {"api_key_set": bool(settings.api_key), "admin_enabled": settings.admin_enabled,
                  "default_engine": service.default_engine(), "max_active_workers": settings.max_active_workers,
                  "public_base_url": settings.public_base_url or None, "hf_token": apply_hf_token()}
    du = shutil.disk_usage(settings.data_dir)
    info["data_disk"] = {"path": str(settings.data_dir), "total": du.total, "free": du.free}
    if gpu := await gpu_memory():
        info["gpu"] = {"free": gpu[0], "total": gpu[1], "name": gpu[2]}
    return info


@router.get("/engines")
async def list_engines():
    return {"data": [manager.status(n, service.engines.get(n)) for n in CATALOG]}


@router.get("/engines/{name}")
async def get_engine(name: str):
    _entry(name)
    return manager.status(name, service.engines.get(name))


class HfToken(BaseModel):
    token: SecretStr


@router.put("/hf-token")
async def set_hf_token(body: HfToken):
    """Store a Hugging Face token for gated models. It is checked first and can never be read back.
    It overrides the container's HF_TOKEN until it is removed."""
    _guard()
    token = body.token.get_secret_value().strip()
    if not token:
        raise HTTPException(400, "the token is empty")
    try:
        account = await asyncio.to_thread(save_hf_token, token)
    except Exception as e:  # noqa: BLE001
        status = getattr(getattr(e, "response", None), "status_code", None)
        # Never echo the exception: it could carry request details.
        if status in (401, 403):
            raise HTTPException(400, "Hugging Face rejected this token") from None
        raise HTTPException(502, f"could not check the token with Hugging Face ({type(e).__name__})") from None
    return {"account": account}


@router.delete("/hf-token")
async def delete_hf_token():
    """Remove the token saved in /ui, falling back to the container's HF_TOKEN if there is one."""
    _guard()
    return {"hf_token": remove_hf_token()}


class Consent(BaseModel):
    accept: bool = True


@router.post("/engines/{name}/consent")
async def consent(name: str, body: Consent):
    _guard()
    _entry(name)
    if body.accept:
        return {"engine": name, "accepted": give_consent(name)}
    revoke_consent(name)
    return {"engine": name, "accepted": None}


class Enabled(BaseModel):
    enabled: bool


@router.post("/engines/{name}/enabled")
async def set_enabled(name: str, body: Enabled):
    """Show or hide an engine in the REST API and MCP. Its files are kept."""
    _guard()
    _entry(name)
    eng = service.engines.get(name)
    if eng is None:
        raise HTTPException(400, f"engine '{name}' is not listed in ENGINES")
    manager.set_enabled(name, body.enabled)
    if not body.enabled and isinstance(eng, WorkerProcessEngine):
        await workers.stop_if_idle(eng)
    return {"engine": name, "enabled": body.enabled}


@router.post("/engines/{name}/setup")
async def setup(name: str):
    """Install an add-on: environment and weights in one job. Run it again to repair."""
    _addon(name)
    if not consent_given(name):
        raise HTTPException(403, f"accept the license first (POST /admin/engines/{name}/consent)")
    return _start(name, "install", lambda job: manager.setup(job, service.engines.get(name)))


@router.delete("/engines/{name}")
async def uninstall(name: str):
    """Remove an add-on's environment and weights. License acceptance and cloned voices are kept."""
    _addon(name)
    return _start(name, "uninstall", lambda job: manager.uninstall(job, service.engines.get(name)))


@router.post("/engines/{name}/install")
async def install(name: str):
    _entry(name)
    return _start(name, "install", lambda job: manager.install(job, service.engines.get(name)))


@router.post("/engines/{name}/weights")
async def download_weights(name: str):
    _entry(name)
    if not consent_given(name):
        raise HTTPException(403, f"accept the license first (POST /admin/engines/{name}/consent)")
    return _start(name, "download", manager.download)


@router.post("/engines/{name}/verify")
async def verify(name: str):
    _entry(name)
    if reason := service.unavailable(name):
        raise HTTPException(400, reason)
    return _start(name, "verify", lambda job: manager.verify(job, service))


@router.post("/engines/{name}/unload")
async def unload(name: str):
    _guard()
    eng = service.engines.get(name)
    if not isinstance(eng, WorkerProcessEngine):
        raise HTTPException(400, f"{name} does not run on this machine")
    await workers.stop(eng)
    return {"engine": name, "loaded": False}


@router.delete("/engines/{name}/env")
async def delete_env(name: str):
    _guard()
    _entry(name)
    if name in manager.active:
        raise HTTPException(409, f"{name} is busy")
    try:
        return await manager.remove_env(name, service.engines.get(name))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.delete("/engines/{name}/weights")
async def delete_weights(name: str):
    _guard()
    _entry(name)
    if name in manager.active:
        raise HTTPException(409, f"{name} is busy")
    return await manager.remove_weights(name, service.engines.get(name))


@router.get("/yt-dlp")
async def ytdlp_status():
    """The add-on for links: to text, and to a video file."""
    job = manager.active.get("yt-dlp")
    return {**links.status(), "enabled": "yt-dlp" not in manager.disabled, "job": job.as_dict(tail=0) if job else None}


@router.post("/yt-dlp")
async def ytdlp_install():
    """Install the add-on, or update it to the latest release."""
    _guard()
    if not links.status()["installed"]:     # a new install starts enabled
        manager.set_enabled("yt-dlp", True)
    return _start("yt-dlp", "update" if links.status()["installed"] else "install", links.install)


@router.post("/yt-dlp/enabled")
async def ytdlp_enabled(body: Enabled):
    """Allow or refuse links in the REST API and MCP. The add-on stays installed."""
    _guard()
    manager.set_enabled("yt-dlp", body.enabled)
    return {"enabled": body.enabled}


@router.delete("/yt-dlp")
async def ytdlp_uninstall():
    return _start("yt-dlp", "uninstall", links.uninstall)


@router.post("/clear")
async def clear():
    """Delete all generated files, the history and the logs of finished jobs. Engines, models and cloned voices are kept."""
    return {**await clear_history(), **await clear_jobs()}


@router.get("/history")
async def get_history(kind: Literal[KINDS] | None = None, page: int = Query(1, ge=1, le=10**6), limit: int = Query(50, ge=1, le=200)):
    """What was created, newest first, with a summary of the generated files. `counts` has the number of entries per kind."""
    _guard()        # it shows what people wrote and said
    entries = history.page(kind, page, limit)
    for e in entries:
        path = settings.outputs_dir / e["file"] if e["file"] else None
        e["url"] = f"/files/{e['file']}" if path and path.is_file() else None
    return {"enabled": settings.history, "keep_seconds": settings.output_ttl_seconds, "counts": history.counts(),
            "files": await asyncio.to_thread(service.output_summary), "data": entries}


@router.delete("/history")
async def clear_history():
    """Delete all generated files and the history."""
    _guard()
    files, size = await asyncio.to_thread(service.clear_outputs)
    history.clear()
    return {"files": files, "bytes": size}


def _history_entry(entry: int) -> dict:
    _guard()
    if (e := history.get(entry)) is None:
        raise HTTPException(404, "not in the history")
    return e


@router.get("/history/{entry}")
async def get_history_entry(entry: int):
    """One entry with its whole text."""
    return _history_entry(entry)


@router.delete("/history/{entry}")
async def delete_history_entry(entry: int):
    """Delete an entry and its file."""
    e = _history_entry(entry)
    if e["file"]:
        (settings.outputs_dir / e["file"]).unlink(missing_ok=True)
    history.remove(entry)
    return {"deleted": entry}


@router.delete("/jobs")
async def clear_jobs():
    """Delete the logs of finished jobs."""
    _guard()
    return {"jobs": manager.clear_jobs()}


@router.get("/jobs")
async def list_jobs():
    return {"data": [j.as_dict(tail=0) for j in reversed(list(manager.jobs.values()))]}


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Stop a running install, download or test."""
    _guard()
    job = manager.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    try:
        await manager.cancel(job)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    return job.as_dict()


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, tail: int = 300):
    job = manager.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job.as_dict(tail=tail)


@ui_router.get("/", include_in_schema=False)
async def root():
    return RedirectResponse("/ui")


@ui_router.get("/ui", include_in_schema=False)
async def ui():
    return FileResponse(STATIC / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})
