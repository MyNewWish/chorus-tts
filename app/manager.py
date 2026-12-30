"""Engine manager behind /ui and /admin: install engine environments, download weights
(license-gated), verify engines, and track long-running jobs.

Engine environments installed here live on the data volume (/data/envs, /data/src), built by the
same recipes the Dockerfile uses (scripts/engines/<env>.sh). Environments baked into the image
(/opt/envs) are read-only from here.
"""
from __future__ import annotations

import asyncio
import collections
import json
import logging
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .config import settings

log = logging.getLogger("chorus-tts.manager")

SCRIPTS_DIR = Path(os.getenv("ENGINE_SCRIPTS_DIR", "/srv/scripts/engines"))
RUNTIME_ENVS = settings.data_dir / "envs"
RUNTIME_SRC = settings.data_dir / "src"
RUNTIME_PYTHON = settings.data_dir / "python"
BAKED_ENVS = Path(settings.envs_dir)
BAKED_SRC = Path(os.getenv("BAKED_SRC_DIR", "/opt/src"))
HF_HUB = Path(os.getenv("HF_HOME", str(settings.data_dir / "hf"))) / "hub"
XET_CACHE = HF_HUB.parent / "xet"  # hf_xet stages chunks here before writing the files
MODELS_DIR = settings.data_dir / "models"
CONSENT_FILE = settings.data_dir / "consent.json"
VERIFY_FILE = settings.data_dir / "verify.json"
DISABLED_FILE = settings.data_dir / "disabled.json"  # engines switched off in /ui


# --------------------------------------------------------------------------- catalog
@dataclass(frozen=True)
class Weights:
    repo: str
    local_dir: str | None = None          # under /data/models; None -> HF cache
    allow_patterns: tuple[str, ...] | None = None

    def path(self) -> Path:
        if self.local_dir:
            return MODELS_DIR / self.local_dir
        return HF_HUB / ("models--" + self.repo.replace("/", "--"))


@dataclass(frozen=True)
class License:
    name: str
    url: str
    consent: bool = False                 # must be accepted before download / use
    summary: str = ""


@dataclass(frozen=True)
class EngineEntry:
    name: str
    kind: str                             # builtin | worker
    title: str
    env: str | None = None                # worker env name (scripts/engines/<env>.sh)
    src: str | None = None                # source checkout dir name, if any
    licenses: tuple[License, ...] = ()
    weights: tuple[Weights, ...] = ()
    weights_note: str = ""
    extras: tuple[str, ...] = ()          # other downloads, relative to /data; deleted on uninstall
    notice: str = ""                      # shown in the UI, no consent needed
    sample: str = "Hello! This is a quick voice check from chorus TTS."


def _qwen_weights() -> tuple[Weights, ...]:
    return tuple(Weights(r) for r in settings.qwen_model_ids().values())


APACHE = "https://www.apache.org/licenses/LICENSE-2.0"
CATALOG: dict[str, EngineEntry] = {e.name: e for e in [
    EngineEntry("qwen3", "builtin", "Qwen3-TTS",
                licenses=(License("Apache-2.0", "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base"),),
                weights=_qwen_weights()),
    EngineEntry("kokoro", "builtin", "Kokoro-82M",
                licenses=(License("Apache-2.0", "https://huggingface.co/hexgrad/Kokoro-82M"),),
                weights=(Weights("hexgrad/Kokoro-82M"),)),
    EngineEntry("edge", "builtin", "Edge TTS",
                licenses=(License("Microsoft online service terms", "https://github.com/rany2/edge-tts"),),
                notice="Online service: the text you synthesize is sent to Microsoft. No local weights."),
    EngineEntry("chatterbox", "worker", "Chatterbox (multilingual)", env="chatterbox",
                licenses=(License("MIT", "https://huggingface.co/ResembleAI/chatterbox"),),
                weights=(Weights("ResembleAI/chatterbox", allow_patterns=(
                    "ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json",
                    "conds.pt", "Cangjie5_TC.json")),),
                notice="Every output carries an imperceptible Perth watermark (Resemble AI)."),
    EngineEntry("indextts2", "worker", "IndexTTS-2", env="indextts", src="index-tts",
                licenses=(
                    License("bilibili Model Use License Agreement",
                            "https://github.com/index-tts/index-tts/blob/main/LICENSE", consent=True,
                            summary="Using the model means accepting bilibili's agreement. Royalty-free, but "
                                    "services with >100M monthly active users need a separate license."),
                    License("CC-BY-NC-4.0 (Amphion MaskGCT semantic codec)", "https://huggingface.co/amphion/MaskGCT",
                            consent=True, summary="IndexTTS-2 loads the MaskGCT codec, which is non-commercial."),
                ),
                weights=(Weights("IndexTeam/IndexTTS-2", local_dir="IndexTTS-2"),),
                weights_note="Auxiliary models (MaskGCT codec, w2v-BERT 2.0, CAMPPlus, BigVGAN) download on "
                             "first use."),
    EngineEntry("cosyvoice3", "worker", "Fun-CosyVoice3 0.5B", env="cosyvoice", src="CosyVoice",
                licenses=(License("Apache-2.0", "https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512"),),
                weights=(Weights("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", local_dir="Fun-CosyVoice3-0.5B-2512"),)),
    EngineEntry("f5", "worker", "F5-TTS v1", env="f5",
                licenses=(License("CC-BY-NC-4.0 (weights)", "https://huggingface.co/SWivid/F5-TTS", consent=True,
                                  summary="Pretrained weights are non-commercial (trained on the Emilia dataset)."),),
                weights=(Weights("SWivid/F5-TTS", allow_patterns=("F5TTS_v1_Base/*",)),
                         Weights("charactr/vocos-mel-24khz")),
                weights_note="Without a reference transcript, F5 also downloads a Whisper model for ASR.",
                extras=("hf/hub/models--openai--whisper-large-v3-turbo",)),
    EngineEntry("breezyvoice", "worker", "BreezyVoice (MediaTek Breeze TTS)", env="breezyvoice", src="BreezyVoice",
                licenses=(License("Apache-2.0", "https://huggingface.co/MediaTek-Research/BreezyVoice"),),
                weights=(Weights("MediaTek-Research/BreezyVoice-300M"),),
                weights_note="The G2PW polyphone model and whisper-base (ASR fallback) download on first use.",
                extras=("hf/hub/models--openai--whisper-base",),
                sample="今天天氣真好，我們一起去台北一零一看看吧。"),
    EngineEntry("piper", "worker", "Piper", env="piper",
                licenses=(License("GPL-3.0 (engine)", "https://github.com/OHF-Voice/piper1-gpl", consent=True,
                                  summary="The Piper engine is GPL-3.0. Each voice has its own dataset license "
                                          "(see its model card in rhasspy/piper-voices)."),),
                weights_note="Voices download on demand (the default voice on first use).", extras=("piper",)),
]}


# --------------------------------------------------------------------------- consent
def _load_consent() -> dict:
    try:
        return json.loads(CONSENT_FILE.read_text("utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def consent_required(name: str) -> bool:
    return any(lic.consent for lic in CATALOG[name].licenses)


def consent_given(name: str) -> bool:
    if not consent_required(name):
        return True
    if name in settings.accept_licenses or "all" in settings.accept_licenses:
        return True
    return name in _load_consent()


def give_consent(name: str) -> dict:
    data = _load_consent()
    data[name] = {"accepted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "licenses": [lic.name for lic in CATALOG[name].licenses if lic.consent]}
    CONSENT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONSENT_FILE.write_text(json.dumps(data, indent=2), "utf-8")
    return data[name]


def revoke_consent(name: str) -> None:
    data = _load_consent()
    if data.pop(name, None) is not None:
        CONSENT_FILE.write_text(json.dumps(data, indent=2), "utf-8")


# --------------------------------------------------------------------------- env / src paths
def env_dir(env: str) -> Path | None:
    """Installed env for a worker: runtime install first, then baked into the image."""
    for base in (RUNTIME_ENVS, BAKED_ENVS):
        d = base / env
        if (d / "bin" / "python").exists() and ((d / ".chorus-installed").exists() or base == BAKED_ENVS):
            return d
    return None


def src_dir(src: str) -> Path:
    for base in (RUNTIME_SRC, BAKED_SRC):
        if (base / src).exists():
            return base / src
    return RUNTIME_SRC / src


def _du(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def _cache_complete(path: Path) -> bool:
    """Downloaded outside the manager (first use, older versions): complete when no partial files remain."""
    if any(path.rglob("*.incomplete")):
        return False
    if (path / "snapshots").is_dir():  # HF cache layout
        return any(f.is_file() or f.is_symlink() for f in (path / "snapshots").rglob("*"))
    return any(f.is_file() for f in path.rglob("*") if ".cache" not in f.parts)


def _has_xet() -> bool:
    try:
        import hf_xet  # noqa: F401
        return True
    except ImportError:
        return False


# --------------------------------------------------------------------------- jobs
@dataclass
class Job:
    id: str
    engine: str
    action: str
    status: str = "running"               # running | succeeded | failed
    started: float = field(default_factory=time.time)
    finished: float | None = None
    log: collections.deque = field(default_factory=lambda: collections.deque(maxlen=3000))
    result: dict | None = None
    error: str | None = None

    def write(self, line: str) -> None:
        self.log.append(line.rstrip("\n"))

    def as_dict(self, tail: int | None = 200) -> dict:
        lines = list(self.log)
        return {"id": self.id, "engine": self.engine, "action": self.action, "status": self.status,
                "started": self.started, "finished": self.finished, "result": self.result, "error": self.error,
                "log": lines[-tail:] if tail else lines}


class EngineManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.active: dict[str, Job] = {}      # engine -> running job
        try:  # last Verify result per engine, kept across restarts
            self.verify_results: dict[str, dict] = json.loads(VERIFY_FILE.read_text("utf-8"))
        except Exception:  # noqa: BLE001
            self.verify_results = {}
        try:
            self.disabled: set[str] = set(json.loads(DISABLED_FILE.read_text("utf-8")))
        except Exception:  # noqa: BLE001
            self.disabled = set()

    def set_enabled(self, name: str, enabled: bool) -> None:
        """Show or hide an engine in the REST API and MCP. `ENGINES` stays the outer limit."""
        disabled = self.disabled - {name} if enabled else self.disabled | {name}
        DISABLED_FILE.write_text(json.dumps(sorted(disabled)), "utf-8")
        self.disabled = disabled

    def _set_verify(self, name: str, res: dict | None) -> None:
        if res is None:
            if self.verify_results.pop(name, None) is None:
                return
        else:
            self.verify_results[name] = res
        try:
            VERIFY_FILE.write_text(json.dumps(self.verify_results, indent=2), "utf-8")
        except OSError:
            log.warning("could not save %s", VERIFY_FILE)

    # ---------------------------------------------------------------- status
    def weights_status(self, entry: EngineEntry) -> dict:
        items = []
        for w in entry.weights:
            p = w.path()
            marker = MODELS_DIR / ".complete" / (w.repo.replace("/", "--") + ".json")
            size = _du(p)
            if size > 0 and (marker.exists() or _cache_complete(p)):
                state = "complete"
            else:
                state = "present" if size > 0 else "missing"
            items.append({"repo": w.repo, "state": state, "bytes": size, "path": str(p)})
        if not items:
            state = "none"
        elif all(i["state"] == "complete" for i in items):
            state = "complete"
        elif all(i["state"] == "missing" for i in items):
            state = "missing"
        else:
            state = "partial"
        return {"state": state, "bytes": sum(i["bytes"] for i in items), "repos": items, "note": entry.weights_note}

    def status(self, name: str, engine=None) -> dict:
        e = CATALOG[name]
        env = None
        if e.kind == "worker":
            d = env_dir(e.env)  # type: ignore[arg-type]
            env = {"installed": d is not None, "path": str(d) if d else None,
                   "source": None if d is None else ("image" if d.parent == BAKED_ENVS else "volume"),
                   "bytes": _du(d) if d else 0, "info": None, "removable": bool(d and d.parent == RUNTIME_ENVS)}
            if d and (d / ".chorus-installed").exists():
                env["info"] = json.loads((d / ".chorus-installed").read_text("utf-8"))
        job = self.active.get(name)
        return {
            "name": name, "title": e.title, "kind": e.kind,
            "allowed": engine is not None,    # listed in ENGINES
            "enabled": engine is not None and name not in self.disabled,
            "description": getattr(engine, "description", ""),
            "languages": list(getattr(engine, "languages", [])),
            "voice_clone": getattr(engine, "supports_clone", False),
            "loaded": bool(getattr(engine, "running", getattr(engine, "_loaded", engine is not None))),
            "env": env,
            "weights": self.weights_status(e),
            "licenses": [lic.__dict__ for lic in e.licenses],
            "consent_required": consent_required(name), "consent_given": consent_given(name),
            "notice": e.notice,
            "job": job.as_dict(tail=0) if job else None,
            "last_verify": self.verify_results.get(name),
        }

    # ---------------------------------------------------------------- jobs
    def start(self, name: str, action: str, coro_fn) -> Job:
        if name in self.active:
            raise RuntimeError(f"{name} is busy ({self.active[name].action}); wait for job {self.active[name].id}")
        job = Job(id=uuid.uuid4().hex[:12], engine=name, action=action)
        self.jobs[job.id] = job
        self.active[name] = job

        async def runner():
            try:
                job.result = await coro_fn(job)
                job.status = "succeeded"
                job.write(f"✔ {action} finished")
            except Exception as e:  # noqa: BLE001
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"
                job.write(f"✘ {action} failed: {job.error}")
                log.exception("job %s %s %s failed", job.id, name, action)
            finally:
                job.finished = time.time()
                self.active.pop(name, None)
                while len(self.jobs) > 200:  # forget old finished jobs
                    oldest = next(iter(self.jobs))
                    if self.jobs[oldest].status == "running":
                        break
                    self.jobs.pop(oldest)

        asyncio.create_task(runner())
        return job

    # ---------------------------------------------------------------- actions
    async def install(self, job: Job, engine) -> dict:
        e = CATALOG[job.engine]
        if e.kind != "worker":
            raise ValueError(f"{e.name} is built into the image; nothing to install")
        script = SCRIPTS_DIR / f"{e.env}.sh"
        if engine is not None and getattr(engine, "running", False):
            job.write("stopping running worker")
            await engine.stop()
        env = {**os.environ, "ENVS_DIR": str(RUNTIME_ENVS), "SRC_DIR": str(RUNTIME_SRC),
               "UV_PYTHON_INSTALL_DIR": str(RUNTIME_PYTHON), "UV_NO_CACHE": "1",
               "UV_PYTHON_PREFERENCE": "only-managed", "VIRTUAL_ENV": ""}
        job.write(f"$ bash {script}")
        proc = await asyncio.create_subprocess_exec(
            "bash", str(script), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env)
        assert proc.stdout is not None
        async for raw in proc.stdout:
            job.write(raw.decode(errors="replace"))
        rc = await proc.wait()
        if rc != 0:
            shutil.rmtree(RUNTIME_ENVS / e.env, ignore_errors=True)  # type: ignore[operator]
            raise RuntimeError(f"install script exited with code {rc}")
        if engine is not None:
            engine.reset_cache()
        return {"env": str(RUNTIME_ENVS / e.env)}  # type: ignore[operator]

    async def download(self, job: Job) -> dict:
        e = CATALOG[job.engine]
        if not consent_given(e.name):
            raise PermissionError("license consent required before downloading weights")
        if not e.weights:
            job.write("nothing to pre-download: " + (e.weights_note or e.notice or "no local weights"))
            return {}
        from huggingface_hub import snapshot_download

        loop = asyncio.get_running_loop()
        workers = settings.hf_download_workers

        async def fetch(w: Weights) -> None:
            # Files within a repo download max_workers at a time; with hf_xet installed, large
            # files are also fetched as parallel chunks. All repos of an engine run concurrently.
            target = w.path()
            job.write(f"downloading {w.repo}" + (f" ({', '.join(w.allow_patterns)})" if w.allow_patterns else "")
                      + f" -> {target}")
            kwargs = {"repo_id": w.repo, "max_workers": workers}
            if w.allow_patterns:
                kwargs["allow_patterns"] = list(w.allow_patterns)
            if w.local_dir:
                kwargs["local_dir"] = str(target)
            fut = loop.run_in_executor(None, lambda: snapshot_download(**kwargs))
            # Progress counts the xet chunk cache too (shared by concurrent repos, so the rate is
            # approximate when an engine has several repos).
            def seen() -> int:
                return _du(target) + _du(XET_CACHE)

            start = last = seen()
            t_last = time.time()
            while not fut.done():
                await asyncio.wait({fut}, timeout=5)
                now_b, now_t = seen(), time.time()
                rate = (now_b - last) / max(now_t - t_last, 1e-6)
                last, t_last = now_b, now_t
                if not fut.done():
                    job.write(f"  {w.repo}: {(now_b - start) / 1e9:.2f} GB fetched, {rate / 1e6:.0f} MB/s")
            await fut
            marker = MODELS_DIR / ".complete" / (w.repo.replace("/", "--") + ".json")
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"repo": w.repo, "at": time.time()}), "utf-8")
            job.write(f"  {w.repo}: done, {_du(target) / 1e9:.2f} GB")

        t0 = time.time()
        await asyncio.gather(*(fetch(w) for w in e.weights))
        job.write(f"all weights downloaded in {time.time() - t0:.0f}s "
                  f"(hf_xet {'on' if _has_xet() else 'off'}, {workers} parallel files per repo)")
        if e.weights_note:
            job.write("note: " + e.weights_note)
        return {"bytes": self.weights_status(e)["bytes"]}

    async def setup(self, job: Job, engine) -> dict:
        """Everything an engine needs: its environment (if missing) and its weights. Also repairs."""
        e = CATALOG[job.engine]
        if not consent_given(e.name):
            raise PermissionError("license consent required before installing")
        if env_dir(e.env) is None:  # type: ignore[arg-type]
            await self.install(job, engine)
        else:
            job.write("program already installed; checking the model files")
        return await self.download(job)

    async def uninstall(self, job: Job, engine) -> dict:
        """Remove the environment, source checkout, weights and other downloads of an add-on."""
        e = CATALOG[job.engine]
        freed = (await self.remove_weights(e.name, engine))["freed_bytes"]
        for rel in e.extras:
            freed += await asyncio.to_thread(_du, settings.data_dir / rel)
            await asyncio.to_thread(shutil.rmtree, settings.data_dir / rel, True)
        d = env_dir(e.env)  # type: ignore[arg-type]
        if d is not None and d.parent == RUNTIME_ENVS:
            freed += await asyncio.to_thread(_du, d)
            await self.remove_env(e.name, engine)
        elif d is not None:
            job.write("the program is part of the image, so only the model files were removed")
        if e.name in self.disabled:  # a later install starts enabled
            self.set_enabled(e.name, True)
        job.write(f"freed {freed / 1e9:.1f} GB")
        return {"freed_bytes": freed}

    async def verify(self, job: Job, service) -> dict:
        from .schemas import SpeechRequest

        e = CATALOG[job.engine]
        if not consent_given(e.name):
            raise PermissionError("license consent required before running this engine")
        public = __import__("app.service", fromlist=["PUBLIC_MODEL_NAMES"]).PUBLIC_MODEL_NAMES[e.name]
        job.write(f"loading {e.name} (the first load can download auxiliary models and take minutes)")
        t0 = time.time()
        await service.engines[e.name].load()
        load_s = time.time() - t0
        job.write(f"loaded in {load_s:.1f}s; synthesizing: {e.sample!r}")
        t1 = time.time()
        out = await service.speak(SpeechRequest(model=public, input=e.sample, response_format="mp3"))
        synth_s = time.time() - t1
        fid = service.save_output(out)
        res = {"ok": True, "at": time.time(), "load_seconds": round(load_s, 1),
               "synth_seconds": round(synth_s, 2), "audio_seconds": out.duration,
               "rtf": round(synth_s / out.duration, 2) if out.duration else None,
               "url": service.file_url(fid), "text": e.sample}
        job.write(f"✔ {out.duration:.1f}s of audio in {synth_s:.1f}s (RTF {res['rtf']})")
        self._set_verify(e.name, res)
        return res

    async def remove_env(self, name: str, engine) -> dict:
        e = CATALOG[name]
        if e.kind != "worker":
            raise ValueError("built-in engines have no removable environment")
        d = env_dir(e.env)  # type: ignore[arg-type]
        if d is None:
            return {"removed": False}
        if d.parent != RUNTIME_ENVS:
            raise ValueError("this environment is baked into the image; it cannot be removed at runtime")
        if engine is not None and getattr(engine, "running", False):
            await engine.stop()
        await asyncio.to_thread(shutil.rmtree, d, True)
        if e.src:
            await asyncio.to_thread(shutil.rmtree, RUNTIME_SRC / e.src, True)
        if engine is not None:
            engine.reset_cache()
        self._set_verify(name, None)
        return {"removed": True}

    async def remove_weights(self, name: str, engine) -> dict:
        e = CATALOG[name]
        if engine is not None and getattr(engine, "running", False):
            await engine.stop()
        freed = 0
        for w in e.weights:
            p = w.path()
            freed += _du(p)
            await asyncio.to_thread(shutil.rmtree, p, True)
            (MODELS_DIR / ".complete" / (w.repo.replace("/", "--") + ".json")).unlink(missing_ok=True)
        self._set_verify(name, None)
        return {"freed_bytes": freed}


manager = EngineManager()
