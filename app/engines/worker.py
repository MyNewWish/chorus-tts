"""Engines that run in isolated Python environments as local HTTP worker processes.

Each extra engine (Chatterbox, IndexTTS-2, CosyVoice 3, F5-TTS, Piper) pins its own
torch / transformers versions, so it lives in /opt/envs/<env> and is started on demand.
A small manager keeps at most MAX_ACTIVE_WORKERS GPU workers alive (LRU eviction) and
stops workers that have been idle for WORKER_IDLE_SECONDS to free VRAM.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from ..audio import change_speed, chunk_text, concat
from ..config import settings
from .base import Engine, SynthRequest, SynthResult, VoiceInfo

log = logging.getLogger("chorus-tts.worker")


@dataclass(frozen=True)
class WorkerSpec:
    name: str
    env: str
    script: str
    gpu: bool
    clone: bool
    cwd: str | None = None              # source checkout name under /data/src or /opt/src
    chunk_chars: int | None = None   # split long text before sending (engine has no own splitter)
    openai_voices: dict | None = None
    description: str = ""
    languages: tuple[str, ...] = ()
    license: str = ""
    instructions: bool = False
    dynamic_languages: bool = False     # derive from the voice catalog (piper)


SPECS: dict[str, WorkerSpec] = {
    "chatterbox": WorkerSpec(
        "chatterbox", "chatterbox", "chatterbox_worker.py", gpu=True, clone=True, chunk_chars=280,
        description="Resemble AI Chatterbox (multilingual, 23 languages), zero-shot clone, emotion exaggeration",
        languages=("ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no",
                   "pl", "pt", "ru", "sv", "sw", "tr", "zh"), license="MIT"),
    "indextts2": WorkerSpec(
        "indextts2", "indextts", "indextts_worker.py", gpu=True, clone=True, cwd="index-tts",
        description="IndexTTS-2 (zh/en), zero-shot clone with emotion control",
        languages=("zh", "en"), license="bilibili Model Use License", instructions=True),
    "cosyvoice3": WorkerSpec(
        "cosyvoice3", "cosyvoice", "cosyvoice_worker.py", gpu=True, clone=True, cwd="CosyVoice",
        description="Fun-CosyVoice3-0.5B, multilingual + Chinese dialects (Cantonese, Sichuanese, ...), "
                    "zero-shot / cross-lingual clone, instructions",
        languages=("zh", "en", "ja", "ko", "de", "es", "fr", "it", "ru", "yue"), license="Apache-2.0",
        instructions=True),
    "f5": WorkerSpec(
        "f5", "f5", "f5_worker.py", gpu=True, clone=True,
        description="F5-TTS v1 Base (en/zh), flow-matching zero-shot clone (CC-BY-NC weights)",
        languages=("en", "zh"), license="code MIT, weights CC-BY-NC-4.0"),
    "breezyvoice": WorkerSpec(
        "breezyvoice", "breezyvoice", "breezyvoice_worker.py", gpu=True, clone=True, cwd="BreezyVoice",
        description="BreezyVoice (MediaTek Research Breeze TTS), Taiwanese Mandarin zero-shot clone, "
                    "bopomofo overrides like 好[:ㄏㄠ3]",
        languages=("zh-TW", "en"), license="Apache-2.0"),
    "piper": WorkerSpec(
        "piper", "piper", "piper_worker.py", gpu=False, clone=False,
        description="Piper (ONNX, CPU), many lightweight voices; language follows the voice",
        license="GPL-3.0 (voices vary)", dynamic_languages=True),
}


REPO_ENV_VARS = {"index-tts": "INDEXTTS_REPO", "CosyVoice": "COSYVOICE_REPO", "BreezyVoice": "BREEZYVOICE_REPO"}


def env_python(spec: WorkerSpec) -> Path:
    """Python of the installed env (runtime install on the volume first, then baked image)."""
    from ..manager import env_dir

    d = env_dir(spec.env)
    if d is not None:
        return d / "bin" / "python"
    return Path(settings.envs_dir) / spec.env / "bin" / "python"


def installed(name: str) -> bool:
    from ..manager import env_dir

    return name in SPECS and env_dir(SPECS[name].env) is not None


def worker_env(spec: WorkerSpec) -> dict:
    """Process env + cwd for running a worker script."""
    from ..manager import src_dir

    env = {**os.environ, "PYTHONPATH": str(settings.workers_dir), "WORKER_DATA_DIR": str(settings.data_dir),
           "VIRTUAL_ENV": ""}
    cwd = str(settings.workers_dir)
    if spec.cwd:
        src = src_dir(spec.cwd)
        cwd = str(src)
        env[REPO_ENV_VARS.get(spec.cwd, "WORKER_REPO")] = str(src)
    return {"env": env, "cwd": cwd}


class WorkerManager:
    def __init__(self) -> None:
        self.workers: dict[str, "WorkerProcessEngine"] = {}
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None

    def register(self, w: "WorkerProcessEngine") -> None:
        self.workers[w.name] = w
        if self._task is None:
            self._task = asyncio.create_task(self._idle_loop())

    async def acquire(self, w: "WorkerProcessEngine") -> None:
        async with self._lock:
            w.last_used = time.time()
            if w.running:
                return
            if w.spec.gpu:
                while True:
                    active = [x for x in self.workers.values() if x.running and x.spec.gpu and x is not w]
                    if len(active) < settings.max_active_workers:
                        break
                    idle = [x for x in active if x.inflight == 0]
                    if not idle:
                        log.warning("all %d GPU workers busy; starting %s anyway", len(active), w.name)
                        break
                    victim = min(idle, key=lambda x: x.last_used)
                    log.info("evicting worker %s to make room for %s", victim.name, w.name)
                    await victim.stop()
            await w.start()

    async def _idle_loop(self) -> None:
        while True:
            await asyncio.sleep(30)
            if settings.worker_idle_seconds <= 0:
                continue
            now = time.time()
            for w in list(self.workers.values()):
                if w.running and w.inflight == 0 and w.name not in settings.preload_engines \
                        and now - w.last_used > settings.worker_idle_seconds:
                    async with self._lock:
                        if w.inflight == 0:
                            log.info("stopping idle worker %s", w.name)
                            await w.stop()

    async def stop_if_idle(self, w: "WorkerProcessEngine") -> None:
        """Free the GPU now, unless a request is running (then the idle loop stops it later)."""
        async with self._lock:
            if w.running and w.inflight == 0:
                await w.stop()

    async def shutdown(self) -> None:
        for w in self.workers.values():
            await w.stop()


manager = WorkerManager()


class WorkerProcessEngine(Engine):
    def __init__(self, name: str, port: int) -> None:
        self.spec = SPECS[name]
        self.name = name
        self.supports_clone = self.spec.clone
        self.description = self.spec.description
        self.languages = list(self.spec.languages)
        self.license = self.spec.license
        self.supports_instructions = self.spec.instructions
        self.dynamic_languages = self.spec.dynamic_languages
        self.uses_gpu = self.spec.gpu
        self.port = port
        self.proc: asyncio.subprocess.Process | None = None
        self.inflight = 0
        self.last_used = 0.0
        self._voices: list[VoiceInfo] | None = None
        self._client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=None)
        manager.register(self)

    def reset_cache(self) -> None:
        self._voices = None

    @property
    def installed(self) -> bool:
        return installed(self.name)

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def start(self) -> None:
        py = env_python(self.spec)
        script = Path(settings.workers_dir) / self.spec.script
        if not installed(self.name):
            raise ValueError(f"engine '{self.name}' is not installed. Install it from /ui "
                             f"or POST /admin/engines/{self.name}/install")
        wenv = worker_env(self.spec)
        log.info("starting worker %s (%s) on port %d", self.name, py, self.port)
        self.proc = await asyncio.create_subprocess_exec(
            str(py), str(script), "--port", str(self.port),
            cwd=wenv["cwd"], env=wenv["env"])
        deadline = time.time() + settings.worker_start_timeout
        while time.time() < deadline:
            if self.proc.returncode is not None:
                self.proc = None
                raise RuntimeError(f"worker {self.name} exited during startup (see container logs)")
            try:
                r = await self._client.get("/health", timeout=2)
                if r.status_code == 200:
                    log.info("worker %s ready", self.name)
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
        await self.stop()
        raise RuntimeError(f"worker {self.name} did not become ready in {settings.worker_start_timeout}s")

    async def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 20)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self.proc = None

    async def load(self) -> None:
        await manager.acquire(self)

    # ------------------------------------------------------------------ helpers
    def _ref_path(self, req: SynthRequest) -> str | None:
        if req.ref_audio is None:
            return None
        key = req.clone_key or hashlib.sha256(req.ref_audio[0].tobytes()).hexdigest()[:24]
        d = settings.data_dir / "tmp" / "refs"
        d.mkdir(parents=True, exist_ok=True)
        p = d / (hashlib.sha1(key.encode()).hexdigest() + ".wav")
        if not p.exists():
            wav, sr = req.ref_audio
            tmp = p.with_suffix(".tmp.wav")
            sf.write(tmp, wav, sr, subtype="PCM_16")
            tmp.replace(p)
        return str(p)

    def _items(self, req: SynthRequest) -> list[dict]:
        if (req.ref_audio is not None or req.clone_key) and not self.supports_clone:
            raise ValueError(f"{self.name} does not support voice cloning")
        texts = chunk_text(req.text, self.spec.chunk_chars) if self.spec.chunk_chars else [req.text]
        if not texts:
            raise ValueError("empty input text")
        base = {"voice": req.voice, "language": req.language, "instructions": req.instructions,
                "speed": req.speed or 1.0, "ref_audio": self._ref_path(req), "ref_text": req.ref_text,
                "options": req.options or {}}
        return [{**base, "text": t} for t in texts]

    async def _post(self, items: list[dict]) -> list[dict]:
        await manager.acquire(self)
        self.inflight += 1
        try:
            r = await self._client.post("/synthesize", json={"items": items})
        finally:
            self.inflight -= 1
            self.last_used = time.time()
        if r.status_code != 200:
            raise RuntimeError(f"{self.name} worker error: {r.text[:500]}")
        return r.json()["results"]

    @staticmethod
    def _decode(res: dict) -> tuple[np.ndarray, int, bool]:
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "worker failed"))
        wav = np.frombuffer(base64.b64decode(res["audio"]), dtype="<f4").astype(np.float32)
        return wav, int(res["sr"]), bool(res.get("speed_applied"))

    async def _assemble(self, req: SynthRequest, results: list[dict]) -> SynthResult:
        parts = [self._decode(r) for r in results]
        sr = parts[0][1]
        audio = concat([p[0] for p in parts], sr)
        if not parts[0][2] and abs((req.speed or 1.0) - 1.0) > 1e-3:
            audio = await asyncio.get_running_loop().run_in_executor(None, change_speed, audio, sr, req.speed)
        return SynthResult(audio=audio, sample_rate=sr)

    # ------------------------------------------------------------------ Engine API
    async def synthesize(self, req: SynthRequest) -> SynthResult:
        items = self._items(req)
        return await self._assemble(req, await self._post(items))

    async def synthesize_many(self, reqs: list[SynthRequest]) -> list[SynthResult | Exception]:
        # One round-trip for the whole batch; the worker may batch natively.
        out: list[SynthResult | Exception | None] = [None] * len(reqs)
        flat: list[dict] = []
        spans: list[tuple[int, int, int]] = []
        for i, r in enumerate(reqs):
            try:
                items = self._items(r)
                spans.append((i, len(flat), len(flat) + len(items)))
                flat.extend(items)
            except Exception as e:  # noqa: BLE001
                out[i] = e
        if flat:
            try:
                results = await self._post(flat)
                for i, a, b in spans:
                    try:
                        out[i] = await self._assemble(reqs[i], results[a:b])
                    except Exception as e:  # noqa: BLE001
                        out[i] = e
            except Exception as e:  # noqa: BLE001
                for i, _, _ in spans:
                    out[i] = e
        return out  # type: ignore[return-value]

    def default_voice(self) -> str | None:
        return None

    async def list_voices(self) -> list[VoiceInfo]:
        """Voice lists come from `<worker> --list-voices`, which does not load any model."""
        if self._voices is None:
            if not self.installed:
                return []
            proc = await asyncio.create_subprocess_exec(
                str(env_python(self.spec)), str(Path(settings.workers_dir) / self.spec.script), "--list-voices",
                **worker_env(self.spec),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            out, _ = await proc.communicate()
            try:
                raw = json.loads(out.decode().strip().splitlines()[-1])
            except Exception:  # noqa: BLE001
                log.warning("could not list voices for %s", self.name)
                return []
            keys = ("id", "name", "language", "gender", "description")
            self._voices = [VoiceInfo(engine=self.name, **{k: x.get(k) for k in keys if x.get(k) is not None
                                                           or k in ("id", "name")}) for x in raw]
        return self._voices
