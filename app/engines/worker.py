"""Engines that run in isolated Python environments as local HTTP worker processes.

Engines pin their own torch / transformers versions, so each runs in its own environment and is
started on demand. WorkerManager queues requests, lets models take turns on the GPU, and moves
them to system memory in between.
"""
from __future__ import annotations

import asyncio
import base64
import collections
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from ..audio import ASR_RATE, NO_SPACES, change_speed, chunk_text, concat, join_text, split_at_pauses
from ..config import settings
from .base import Engine, SynthRequest, SynthResult, Transcript, VoiceInfo, Word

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
    default_voice: str | None = None
    kind: str = "speech"             # speech | sound | asr
    max_seconds: float = 0           # sound and ASR engines: longest clip
    piece_seconds: float = 180       # ASR: longest part transcribed at once. Bounds the memory and how long others wait
    two_passes: bool = False         # ASR: word times come from a second pass over the recording
    gpu_gb: float = 0                # model size on the GPU, until a first run has measured it
    batches: bool = False            # synth_batch runs items together: send waiting requests in one call
    description: str = ""
    languages: tuple[str, ...] = ()
    license: str = ""
    instructions: bool = False
    dynamic_languages: bool = False     # derive from the voice catalog (piper)


def _asr(name: str, env: str, *, gpu: bool = True, **more) -> WorkerSpec:
    return WorkerSpec(name, env, f"{env}_worker.py", gpu=gpu, clone=False, kind="asr",
                      max_seconds=settings.asr_max_minutes * 60, **more)


QWEN_ASR_LANGUAGES = ("zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it", "ko", "ru", "th", "vi", "ja", "tr", "hi",
                      "ms", "nl", "sv", "da", "fi", "pl", "cs", "fil", "fa", "el", "ro", "hu", "mk")
WHISPER_LANGUAGES = tuple(
    "en zh yue ja ko de es fr it pt ru ar hi nl pl tr sv da fi no cs el he hu id ms ro th uk vi af am as az ba be bg bn bo br "
    "bs ca cy et eu fa fo gl gu ha haw hr ht hy is jw ka kk km kn la lb ln lo lt lv mg mi mk ml mn mr mt my ne nn oc pa ps "
    "sa sd si sk sl sn so sq sr su sw ta te tg tk tl tt ur uz yi yo".split())
# The order also decides which speech-to-text engine is used while the default one is not available.
SPECS: dict[str, WorkerSpec] = {
    "qwen3": WorkerSpec(
        "qwen3", "core", "qwen3_worker.py", gpu=True, clone=True, chunk_chars=settings.max_chunk_chars,
        default_voice=settings.qwen_default_speaker,
        description="Qwen3-TTS 12Hz: 9 built-in speakers, style instructions, 3-second voice cloning",
        languages=("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"), license="Apache-2.0",
        instructions=True, gpu_gb=4.2, batches=True),
    "kokoro": WorkerSpec(
        "kokoro", "core", "kokoro_worker.py", gpu=True, clone=False, default_voice=settings.kokoro_default_voice,
        description="Kokoro-82M: very fast preset voices; language follows the voice prefix",
        languages=("en-GB", "en-US", "es", "fr", "hi", "it", "ja", "pt-BR", "zh"), license="Apache-2.0", gpu_gb=0.4),
    "chatterbox": WorkerSpec(
        "chatterbox", "chatterbox", "chatterbox_worker.py", gpu=True, clone=True, chunk_chars=280,
        description="Resemble AI Chatterbox (multilingual, 23 languages), zero-shot clone, emotion exaggeration",
        languages=("ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no",
                   "pl", "pt", "ru", "sv", "sw", "tr", "zh"), license="MIT", gpu_gb=3.3),
    "indextts2": WorkerSpec(
        "indextts2", "indextts", "indextts_worker.py", gpu=True, clone=True, cwd="index-tts",
        description="IndexTTS-2 (zh/en), zero-shot clone with emotion control",
        languages=("zh", "en"), license="bilibili Model Use License", instructions=True,
        gpu_gb=6.8),
    "cosyvoice3": WorkerSpec(
        "cosyvoice3", "cosyvoice", "cosyvoice_worker.py", gpu=True, clone=True, cwd="CosyVoice",
        description="Fun-CosyVoice3-0.5B, multilingual + Chinese dialects (Cantonese, Sichuanese, ...), "
                    "zero-shot / cross-lingual clone, instructions",
        languages=("zh", "en", "ja", "ko", "de", "es", "fr", "it", "ru", "yue"), license="Apache-2.0",
        instructions=True, gpu_gb=3.5),
    "f5": WorkerSpec(
        "f5", "f5", "f5_worker.py", gpu=True, clone=True,
        description="F5-TTS v1 Base (en/zh), flow-matching zero-shot clone (CC-BY-NC weights)",
        languages=("en", "zh"), license="code MIT, weights CC-BY-NC-4.0", gpu_gb=0.8),
    "breezyvoice": WorkerSpec(
        "breezyvoice", "breezyvoice", "breezyvoice_worker.py", gpu=True, clone=True, cwd="BreezyVoice",
        description="BreezyVoice (MediaTek Research Breeze TTS), Taiwanese Mandarin zero-shot clone, "
                    "bopomofo overrides like 好[:ㄏㄠ3]",
        languages=("zh-TW", "en"), license="Apache-2.0", gpu_gb=1.9),
    "piper": WorkerSpec(
        "piper", "piper", "piper_worker.py", gpu=False, clone=False,
        description="Piper (ONNX, CPU), many lightweight voices; language follows the voice",
        license="GPL-3.0 (voices vary)", dynamic_languages=True),
    "stable-audio-3-sfx": WorkerSpec(
        "stable-audio-3-sfx", "stableaudio", "stableaudio_worker.py", gpu=True, clone=False, kind="sound",
        gpu_gb=1.7, max_seconds=120, description="Stable Audio 3 Small-SFX: sound effects from a text prompt, 44.1 kHz stereo",
        languages=("en",), license="Stability AI Community License"),
    "stable-audio-open": WorkerSpec(
        "stable-audio-open", "stableaudio", "stableaudio_worker.py", gpu=True, clone=False, kind="sound",
        gpu_gb=2.9, max_seconds=47, description="Stable Audio Open 1.0: sound effects and short music loops from a text "
                                    "prompt, 44.1 kHz stereo",
        languages=("en",), license="Stability AI Community License"),
    "qwen3-asr": _asr(
        "qwen3-asr", "qwen3asr", gpu_gb=4.1, two_passes=True, languages=QWEN_ASR_LANGUAGES, license="Apache-2.0",
        description="Qwen3-ASR 1.7B: accurate speech to text in 30 languages"),
    "qwen3-asr-0.6b": _asr(
        "qwen3-asr-0.6b", "qwen3asr", gpu_gb=1.6, two_passes=True, languages=QWEN_ASR_LANGUAGES, license="Apache-2.0",
        description="Qwen3-ASR 0.6B: needs half the GPU memory of the 1.7B model, and is less accurate"),
    "whisper-turbo": _asr(
        "whisper-turbo", "whisper", gpu_gb=1.7, languages=WHISPER_LANGUAGES, license="MIT",
        description="Whisper large-v3-turbo: speech to text in 100 languages, very fast and accurate"),
    "whisper-large-v3": _asr(
        "whisper-large-v3", "whisper", gpu_gb=3.2, languages=WHISPER_LANGUAGES, license="MIT",
        description="Whisper large-v3: speech to text in 100 languages, the largest Whisper model"),
    "parakeet": _asr(
        "parakeet", "onnxasr", gpu=False, license="CC-BY-4.0",
        piece_seconds=30,       # with 60 it can skip speech after a long silence
        languages=("en", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt",
                   "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk"),
        description="Parakeet TDT 0.6B v3: fast speech to text on the CPU, in 25 European languages"),
    "cohere-nano": _asr(
        "cohere-nano", "onnxasr", gpu=False, piece_seconds=30, license="Apache-2.0",
        languages=("en", "ar", "de", "el", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"),
        description="Cohere Transcribe 2 Nano: speech to text on the CPU, in 14 languages"),
    "sensevoice": _asr(
        "sensevoice", "onnxasr", gpu=False, piece_seconds=25, license="FunASR Model License",
        languages=("zh", "yue", "en", "ja", "ko"),
        description="SenseVoice Small: speech to text on the CPU, for Chinese, Cantonese, English, Japanese and Korean"),
    "whisper-small": _asr(
        "whisper-small", "whisper", gpu=False, license="MIT", languages=tuple(x for x in WHISPER_LANGUAGES if x != "yue"),
        description="Whisper small: speech to text on the CPU, in 99 languages"),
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
    from ..manager import is_installed

    return name in SPECS and is_installed(name)


def worker_env(spec: WorkerSpec) -> dict:
    """Process env + cwd for running a worker script."""
    from ..manager import CATALOG, src_dir

    env = {**os.environ, "PYTHONPATH": str(settings.workers_dir), "WORKER_DATA_DIR": str(settings.data_dir),
           "VIRTUAL_ENV": "", "WORKER_ENGINE": spec.name}
    if not CATALOG[spec.name].gated:   # third-party code gets the Hugging Face token only when it needs it
        env.pop("HF_TOKEN", None)
    if spec.name == "qwen3":
        env["QWEN_MODELS"] = json.dumps(settings.qwen_model_ids())
    cwd = str(settings.workers_dir)
    if spec.kind == "asr":
        env["ASR_CPU_THREADS"] = str(settings.asr_cpu_threads)
        if not spec.gpu:        # also for what numpy computes
            env["OMP_NUM_THREADS"] = env["ASR_CPU_THREADS"]
    if spec.cwd:
        src = src_dir(spec.cwd)
        cwd = str(src)
        env[REPO_ENV_VARS.get(spec.cwd, "WORKER_REPO")] = str(src)
    return {"env": env, "cwd": cwd}


class BusyError(RuntimeError):
    """The server cannot take or finish this request now; the client should retry (HTTP 503)."""


@dataclass
class _Job:
    items: list[dict]
    future: asyncio.Future
    queued: float


def _meminfo_available() -> int:
    """Free system memory in bytes, respecting a container memory limit."""
    free = 1 << 62
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                free = int(line.split()[1]) * 1024
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit != "max":
            free = min(free, int(limit) - int(Path("/sys/fs/cgroup/memory.current").read_text()))
    except (OSError, ValueError):
        pass
    return free


async def gpu_memory() -> tuple[int, int, str] | None:
    """(free bytes, total bytes, name) of the first GPU. Other programs share it, so ask the driver."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi", "--query-gpu=memory.free,memory.total,name", "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await proc.communicate()
        free, total, name = out.decode().splitlines()[0].split(", ", 2)
        return int(free) << 20, int(total) << 20, name
    except (OSError, ValueError, IndexError):
        return None


class WorkerManager:
    """Queue in front of the workers, so models take turns on a GPU shared with other programs.

    Each worker is in one of three places: on the GPU, parked in system memory, or not running.
    At most MAX_ACTIVE_WORKERS engines are on the GPU. Requests queue per engine, and once its queue
    is empty the engine leaves the GPU (GPU_IDLE_SECONDS delays that). A request, or a batch, is one
    job and is never interrupted. The engine on the GPU goes first for up to TURN seconds; after
    that, the other engine whose request has waited longest does. CPU workers skip the GPU rules.
    """

    TURN = 30.0
    MIN_FREE_RAM = 4 << 30       # never park a model if that leaves less system memory than this
    GPU_HEADROOM = 1 << 30       # room to generate, on top of the model itself

    def __init__(self) -> None:
        self.workers: dict[str, "WorkerProcessEngine"] = {}
        self._pending: dict[str, collections.deque[_Job]] = {}
        self._busy: set[str] = set()              # engines with a call in progress
        self._current: dict[str, list[_Job]] = {}  # and the jobs in that call
        self._lock = asyncio.Lock()               # one start / stop / park / unpark at a time
        self._tasks: set[asyncio.Task] = set()

    def register(self, w: "WorkerProcessEngine") -> None:
        self.workers[w.name] = w
        self._pending[w.name] = collections.deque()
        if not self._tasks:
            self._spawn(self._idle_loop())

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    # ------------------------------------------------------------- queue
    async def submit(self, w: "WorkerProcessEngine", items: list[dict], accepted: bool = False) -> list[dict]:
        """Queue items and wait for their results. No items: just load the engine.
        accepted: they belong to a request that already runs, so a full queue does not turn them away."""
        if not accepted and sum(map(len, self._pending.values())) >= settings.max_queue:
            raise BusyError("too many requests are waiting; try again later")
        job = _Job(items, asyncio.get_running_loop().create_future(), time.monotonic())
        self._pending[w.name].append(job)
        self._pump()
        return await job.future

    def _next(self) -> "WorkerProcessEngine | None":
        ready = [w for n, w in self.workers.items() if self._pending[n] and n not in self._busy]
        for w in ready:
            if not w.spec.gpu:
                return w
        if not ready or sum(self.workers[n].spec.gpu for n in self._busy) >= settings.max_active_workers:
            return None
        waiting = lambda w: self._pending[w.name][0].queued  # noqa: E731
        loaded = [w for w in ready if w.on_gpu and time.monotonic() - w.turn_started < self.TURN]
        others = [w for w in ready if not w.on_gpu]
        return min(loaded or others or ready, key=waiting)

    def _pump(self) -> None:
        while (w := self._next()) is not None:
            self._busy.add(w.name)
            self._spawn(self._run(w))

    async def _run(self, w: "WorkerProcessEngine") -> None:
        jobs: list[_Job] = []
        try:
            if w.spec.batches:  # let requests that arrive together share one call
                await asyncio.sleep(settings.batch_wait_ms / 1000)
            queue = self._pending[w.name]
            n = 0
            while queue and (not jobs or w.spec.batches and n + len(queue[0].items) <= settings.max_batch_items):
                job = queue.popleft()
                if not job.future.done():  # the caller may have given up
                    jobs.append(job)
                    n += len(job.items)
            if not jobs:
                return
            self._current[w.name] = jobs
            await self._make_ready(w)
            results = await w.call([it for job in jobs for it in job.items]) if n else []
            at = 0
            for job in jobs:
                part, at = results[at:at + len(job.items)], at + len(job.items)
                if not job.future.done():
                    job.future.set_result(part)
        except Exception as e:  # noqa: BLE001
            for job in jobs:
                if not job.future.done():
                    job.future.set_exception(e)
        finally:
            self._current.pop(w.name, None)
            w.last_used = time.time()
            try:
                if not self._pending[w.name] and settings.gpu_idle_seconds == 0:
                    async with self._lock:
                        await self._leave_gpu(w)
            finally:
                self._busy.discard(w.name)
                self._pump()

    # ------------------------------------------------------------- placement
    async def _make_ready(self, w: "WorkerProcessEngine") -> None:
        if w.running and (w.on_gpu or not w.spec.gpu):  # w is busy, so nothing moves it meanwhile
            return
        async with self._lock:
            if w.spec.gpu:
                while len(others := [x for x in self.workers.values() if x.on_gpu and x is not w]) \
                        >= settings.max_active_workers:
                    await self._leave_gpu(min((x for x in others if x.name not in self._busy),
                                              key=lambda x: x.last_used))
                await self._wait_for_gpu(w)
            if self._abandoned(w):
                raise RuntimeError("cancelled")
            if w.running:
                try:
                    await w.unpark()
                except Exception as e:  # half on the GPU: start clean next time
                    await w.stop()
                    raise BusyError(f"could not move {w.name} back to the GPU; try again later") from e
            else:
                await w.start()
            w.turn_started = time.monotonic()

    async def _wait_for_gpu(self, w: "WorkerProcessEngine") -> None:
        """Other programs use this GPU too: wait a while for room instead of failing halfway."""
        deadline = time.monotonic() + settings.gpu_wait_seconds
        need = w.gpu_bytes + self.GPU_HEADROOM
        while not self._abandoned(w) and (mem := await gpu_memory()) and mem[0] < need:
            if time.monotonic() > deadline:
                raise BusyError(f"the GPU is busy: {w.name} needs about {need / 1e9:.1f} GB, "
                                f"{mem[0] / 1e9:.1f} GB is free")
            await asyncio.sleep(1)

    async def _leave_gpu(self, w: "WorkerProcessEngine") -> None:
        if not w.running or not w.on_gpu:
            return
        need = w.gpu_bytes + self.MIN_FREE_RAM
        while _meminfo_available() < need:
            parked = [x for x in self.workers.values() if x.running and x.spec.gpu and not x.on_gpu]
            if not parked:
                log.info("not enough system memory to park %s; stopping it", w.name)
                return await w.stop()
            await min(parked, key=lambda x: x.last_used).stop()
        try:
            await w.park()
        except Exception as e:  # noqa: BLE001
            log.warning("could not park %s (%s); stopping it", w.name, e)
            await w.stop()

    async def _idle_loop(self) -> None:
        while True:
            await asyncio.sleep(5)
            for w in list(self.workers.values()):
                try:
                    await self._check_idle(w)
                except Exception:  # noqa: BLE001
                    log.exception("idle check of %s failed", w.name)

    async def _check_idle(self, w: "WorkerProcessEngine") -> None:
        async with self._lock:
            idle = time.time() - w.last_used
            if not w.running or w.name in self._busy or self._pending[w.name]:
                return
            if 0 < settings.worker_idle_seconds < idle and w.name not in settings.preload_engines:
                log.info("stopping idle worker %s", w.name)
                await w.stop()
            elif w.on_gpu and 0 <= settings.gpu_idle_seconds < idle:
                await self._leave_gpu(w)

    async def stop(self, w: "WorkerProcessEngine") -> None:
        """Stop it now, even if that fails a running request."""
        async with self._lock:
            await w.stop()

    def _abandoned(self, w: "WorkerProcessEngine") -> bool:
        jobs = self._current.get(w.name)
        return bool(jobs) and all(j.future.cancelled() for j in jobs)

    def abandon(self, w: "WorkerProcessEngine") -> None:
        """After cancelling a request: stop the engine if it is working (or loading) for nobody else."""
        if self._abandoned(w):
            w.kill()

    async def stop_if_idle(self, w: "WorkerProcessEngine") -> None:
        """Free its memory now, unless a request is running (then the idle loop stops it later)."""
        async with self._lock:
            if w.running and w.name not in self._busy:
                await w.stop()

    async def shutdown(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        for w in self.workers.values():
            await w.stop()


manager = WorkerManager()


class WorkerProcessEngine(Engine):
    PIECE_TRIES = 10            # when the GPU is full; each try waits up to GPU_WAIT_SECONDS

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
        self.kind = self.spec.kind
        self.port = port
        self.proc: asyncio.subprocess.Process | None = None
        self._on_gpu = False
        self.gpu_bytes = int(self.spec.gpu_gb * 1e9)   # size of the model on the GPU, updated by every call
        self.last_used = 0.0
        self.turn_started = 0.0     # when it last came to the GPU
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

    @property
    def on_gpu(self) -> bool:
        return self._on_gpu and self.running    # a crashed worker holds nothing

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
        deadline = time.monotonic() + settings.worker_start_timeout
        while time.monotonic() < deadline:
            if self.proc.returncode is not None:
                self.proc = None
                raise RuntimeError(f"worker {self.name} exited during startup (see container logs)")
            try:
                r = await self._client.get("/health", timeout=2)
                if r.status_code == 200:
                    self._on_gpu = self.spec.gpu
                    log.info("worker %s ready", self.name)
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
        await self.stop()
        raise RuntimeError(f"worker {self.name} did not become ready in {settings.worker_start_timeout}s")

    async def park(self) -> None:
        t0 = time.time()
        self._on_gpu = False      # first, so that a request arriving now waits for it to come back
        r = await self._client.post("/park")
        r.raise_for_status()
        log.info("%s left the GPU in %.1fs (%.1f GB still held)", self.name, time.time() - t0,
                 r.json()["gpu_bytes"] / 1e9)

    async def unpark(self) -> None:
        t0 = time.time()
        (await self._client.post("/unpark")).raise_for_status()
        self._on_gpu = True
        log.info("%s back on the GPU in %.1fs", self.name, time.time() - t0)

    def kill(self) -> None:
        """End the process without waiting for it or for the manager's lock, even while it is loading."""
        if self.running:
            log.info("killing worker %s: its request was cancelled", self.name)
            self.proc.kill()  # type: ignore[union-attr]

    async def stop(self) -> None:
        self._on_gpu = False
        proc, self.proc = self.proc, None
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), 20)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()

    async def load(self) -> None:
        await manager.submit(self, [])

    # ------------------------------------------------------------------ helpers
    def _ref_path(self, req: SynthRequest) -> str | None:
        if req.ref_audio is None:
            return None
        key = req.clone_key or hashlib.sha256(req.ref_audio[0].tobytes()).hexdigest()[:24]
        d = settings.data_dir / "tmp" / "refs"
        d.mkdir(parents=True, exist_ok=True)
        p = d / (hashlib.sha1(key.encode()).hexdigest() + ".wav")
        if p.exists():
            p.touch()     # still in use: cleanup_loop deletes clips by age
        else:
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
                "voice_design": req.voice_design, "options": req.options or {}}
        return [{**base, "text": t} for t in texts]

    async def call(self, items: list[dict]) -> list[dict]:
        """One round-trip to the running worker. Only the manager calls this."""
        try:
            r = await self._client.post("/synthesize", json={"items": items})
        except httpx.HTTPError as e:
            raise RuntimeError(f"the {self.name} worker stopped while handling the request (see container logs)") from e
        if r.status_code != 200:
            raise RuntimeError(f"{self.name} worker error: {r.text[:500]}")
        body = r.json()
        if not any("align" in it for it in items):      # that is a second, smaller model
            self.gpu_bytes = body.get("gpu_bytes") or self.gpu_bytes
        return body["results"]

    @staticmethod
    def _check(res: dict) -> None:
        if not res.get("ok"):
            kind, _, msg = res.get("error", "worker failed").partition(": ")
            if kind == "ValueError":
                raise ValueError(msg)
            if kind == "OutOfMemoryError" or "out of memory" in msg.lower():      # torch, CTranslate2
                raise BusyError("the GPU ran out of memory; other programs may be using it. Try again later")
            raise RuntimeError(res.get("error", "worker failed"))

    @classmethod
    def _decode(cls, res: dict) -> tuple[np.ndarray, int, bool]:
        cls._check(res)
        wav = np.frombuffer(base64.b64decode(res["audio"]), dtype="<f4").astype(np.float32)
        if res.get("channels", 1) > 1:
            wav = wav.reshape(-1, res["channels"])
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
        return await self._assemble(req, await manager.submit(self, items))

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
                results = await manager.submit(self, flat)
                for i, a, b in spans:
                    try:
                        out[i] = await self._assemble(reqs[i], results[a:b])
                    except Exception as e:  # noqa: BLE001
                        out[i] = e
            except Exception as e:  # noqa: BLE001
                for i, _, _ in spans:
                    out[i] = e
        return out  # type: ignore[return-value]

    async def transcribe(self, wav: Path, language: str | None, timestamps: bool = False) -> Transcript:
        """wav: a 16 kHz mono file of any length. timestamps: also return the time of every word."""
        pieces = await asyncio.to_thread(split_at_pauses, wav, self.spec.piece_seconds)
        items = [{"audio": str(wav), "start": a, "stop": b, "language": language, "timestamps": timestamps}
                 for a, b in pieces]
        results = await self._pieces(items)
        spoken = collections.Counter()
        for r in results:
            spoken[r["language"]] += len(r["text"])
        main = spoken.most_common(1)[0][0]
        words = None
        if timestamps:
            if self.spec.two_passes:
                said = [i for i, r in enumerate(results) if r["text"]]
                timed = await self._pieces([{**items[i], "align": results[i]["text"],
                                             "language": results[i]["language"], "main_language": main} for i in said],
                                           accepted=True)
                for i, t in zip(said, timed):
                    results[i] = t
            words = []
            for (start, stop), r in zip(pieces, results):
                parts = [p for p in r.get("words") or [] if p[0]]
                if r["text"] and not parts:     # the engine found no times: spread the text evenly
                    chars = re.findall(r"\s*\S", r["text"])
                    step = (stop - start) / ASR_RATE / len(chars)
                    parts = [(c, i * step, (i + 1) * step) for i, c in enumerate(chars)]
                for n, (text, a, b) in enumerate(parts):
                    if n == 0 and words and not text[0].isspace() and not (
                            NO_SPACES.match(text[0]) or NO_SPACES.match(words[-1].text[-1])):
                        text = f" {text}"
                    words.append(Word(text, start / ASR_RATE + a, start / ASR_RATE + b))
        return Transcript(text=join_text([r["text"] for r in results]), language=main, words=words)

    async def _pieces(self, items: list[dict], accepted: bool = False) -> list[dict]:
        """Run the pieces of one recording in order. accepted: see WorkerManager.submit.

        Every piece is a job of its own, so other engines get their turn in between. The next piece is
        always queued already; otherwise the model would leave the GPU after each one."""
        async def run(i: int) -> dict:
            first = i == 0 and not accepted
            for left in reversed(range(self.PIECE_TRIES)):
                try:
                    res = (await manager.submit(self, [items[i]], accepted=not first))[0]
                    self._check(res)
                    return res
                except BusyError as e:      # do not lose the finished pieces to a GPU that is full for a while
                    if first or not left:
                        raise
                    log.warning("piece %d of %d has to wait: %s", i + 1, len(items), e)
                    await asyncio.sleep(5)

        results: list[dict] = []
        tasks = [asyncio.create_task(run(0))] if items else []
        try:
            for i in range(len(items)):
                if i + 1 < len(items):
                    tasks.append(asyncio.create_task(run(i + 1)))
                results.append(await tasks[i])
        finally:
            for t in tasks:         # failed or cancelled: the piece on the GPU is the last one
                t.cancel()
        return results

    def default_voice(self) -> str | None:
        return self.spec.default_voice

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
