"""Admin API used by the /ui engine manager (protected by API_KEY like the rest of the API)."""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

from .config import settings
from .engines.worker import WorkerProcessEngine
from .engines.worker import manager as workers
from .manager import CATALOG, consent_given, give_consent, manager, revoke_consent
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
                  "default_engine": settings.default_engine, "max_active_workers": settings.max_active_workers,
                  "public_base_url": settings.public_base_url or None}
    du = shutil.disk_usage(settings.data_dir)
    info["data_disk"] = {"path": str(settings.data_dir), "total": du.total, "free": du.free}
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["gpu"] = {"name": torch.cuda.get_device_name(0), "total": total, "free": free}
    except Exception:  # noqa: BLE001
        pass
    return info


@router.get("/engines")
async def list_engines():
    return {"data": [manager.status(n, service.engines.get(n)) for n in CATALOG]}


@router.get("/engines/{name}")
async def get_engine(name: str):
    _entry(name)
    return manager.status(name, service.engines.get(name))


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
    if eng is None or not hasattr(eng, "stop"):
        raise HTTPException(400, "only worker engines can be unloaded at runtime")
    await eng.stop()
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


@router.get("/jobs")
async def list_jobs():
    return {"data": [j.as_dict(tail=0) for j in reversed(list(manager.jobs.values()))]}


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
