"""Qwen3-TTS engine with dynamic micro-batching on the GPU.

Three Qwen3-TTS checkpoints are used (each optional):
  * CustomVoice  - 9 built-in speakers + natural-language style `instruct`
  * Base         - zero-shot voice cloning from a ~3s reference clip
  * VoiceDesign  - create a voice from a text description (1.7B only)

Concurrent requests (and chunks of long texts) are collected for up to
BATCH_WAIT_MS and executed as a single batched `generate_*` call.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from ..audio import change_speed, chunk_text, concat, to_float32
from ..config import settings
from .base import Engine, SynthRequest, SynthResult, VoiceInfo

log = logging.getLogger("chorus-tts.qwen3")

LANG_MAP = {
    "auto": "Auto", "zh": "Chinese", "cn": "Chinese", "en": "English", "ja": "Japanese",
    "jp": "Japanese", "ko": "Korean", "de": "German", "fr": "French", "ru": "Russian",
    "pt": "Portuguese", "es": "Spanish", "it": "Italian",
}

OPENAI_VOICE_MAP = {
    "alloy": "Serena", "ash": "Aiden", "ballad": "Dylan", "coral": "Vivian", "echo": "Ryan",
    "fable": "Aiden", "onyx": "Uncle_Fu", "nova": "Vivian", "sage": "Serena",
    "shimmer": "Ono_Anna", "verse": "Eric",
}

SPEAKER_INFO = {
    "Vivian": ("Chinese", "female"), "Serena": ("Chinese", "female"),
    "Uncle_Fu": ("Chinese", "male"), "Dylan": ("Chinese (Beijing)", "male"),
    "Eric": ("Chinese (Sichuan)", "male"), "Ryan": ("English", "male"),
    "Aiden": ("English", "male"), "Ono_Anna": ("Japanese", "female"),
    "Sohee": ("Korean", "female"),
}


def norm_language(lang: str | None) -> str:
    if not lang:
        return "Auto"
    key = lang.strip().lower().split("-")[0].split("_")[0]
    if key in LANG_MAP:
        return LANG_MAP[key]
    return lang.strip().capitalize()


@dataclass
class _Job:
    kind: str  # custom | clone | design
    text: str
    language: str
    speaker: str | None = None
    instruct: str | None = None
    clone_key: str | None = None
    ref_audio: tuple[np.ndarray, int] | None = None
    ref_text: str | None = None
    future: asyncio.Future = field(default=None)  # type: ignore[assignment]

    @property
    def group(self) -> tuple:
        # Clone jobs with different reference voices can share a batch:
        # generate_voice_clone accepts one prompt item per sample.
        return (self.kind,)


class Qwen3Engine(Engine):
    name = "qwen3"
    supports_clone = True
    uses_gpu = True
    supports_instructions = True
    license = "Apache-2.0"
    description = "Qwen3-TTS 12Hz: 9 built-in speakers, style instructions, 3-second voice cloning"
    languages = ["zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"]

    def __init__(self) -> None:
        self.models: dict[str, object] = {}
        self.sample_rate = 24000
        self.speakers: list[str] = list(SPEAKER_INFO)
        self._queue: asyncio.Queue[_Job] | None = None
        self._worker: asyncio.Task | None = None
        # One thread => GPU work is serialized; batching gives the parallelism.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen3-gpu")
        self._prompt_cache: OrderedDict[str, object] = OrderedDict()
        self._load_lock = asyncio.Lock()
        self._loaded = False

    # ------------------------------------------------------------------ loading
    def _load_sync(self) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel

        dtype = getattr(torch, settings.qwen_dtype)
        device = settings.device if settings.device != "cuda" else "cuda:0"
        for kind, model_id in settings.qwen_model_ids().items():
            t0 = time.time()
            log.info("Loading Qwen3-TTS %s model %s", kind, model_id)
            self.models[kind] = Qwen3TTSModel.from_pretrained(
                model_id, device_map=device, dtype=dtype,
                attn_implementation=settings.qwen_attn,
            )
            log.info("Loaded %s in %.1fs", model_id, time.time() - t0)
        custom = self.models.get("custom")
        if custom is not None and hasattr(custom, "get_supported_speakers"):
            try:
                self.speakers = list(custom.get_supported_speakers())
            except Exception:  # noqa: BLE001
                pass

    async def load(self) -> None:
        async with self._load_lock:
            if self._loaded:
                return
            await asyncio.get_running_loop().run_in_executor(self._executor, self._load_sync)
            self._queue = asyncio.Queue()
            self._worker = asyncio.create_task(self._batch_loop())
            self._loaded = True

    # ------------------------------------------------------------------ voices
    def default_voice(self) -> str:
        return settings.qwen_default_speaker

    def map_openai_voice(self, voice: str) -> str | None:
        return OPENAI_VOICE_MAP.get(voice.lower())

    def resolve_speaker(self, voice: str | None) -> str | None:
        if not voice:
            return self.default_voice()
        for s in self.speakers:
            if s.lower() == voice.lower():
                return s
        return self.map_openai_voice(voice)

    async def list_voices(self) -> list[VoiceInfo]:
        out = []
        for s in self.speakers:
            lang, gender = SPEAKER_INFO.get(s, (None, None))
            out.append(VoiceInfo(id=s, engine=self.name, name=s, language=lang, gender=gender,
                                 description="Qwen3-TTS CustomVoice speaker; speaks all 10 supported languages"))
        return out

    # ------------------------------------------------------------------ synth
    async def synthesize(self, req: SynthRequest) -> SynthResult:
        await self.load()
        language = norm_language(req.language)
        if req.ref_audio is not None or req.clone_key:
            kind = "clone"
            if "base" not in self.models:
                raise RuntimeError("Voice cloning model (Qwen3-TTS Base) is not loaded")
        elif req.voice_design:
            kind = "design"
            if "design" not in self.models:
                raise RuntimeError("VoiceDesign model not enabled (set QWEN_ENABLE_DESIGN=true)")
            if not req.instructions:
                raise ValueError("voice design requires `instructions` describing the voice")
        else:
            kind = "custom"
            if "custom" not in self.models:
                raise RuntimeError("CustomVoice model is not loaded")
        speaker = self.resolve_speaker(req.voice) if kind == "custom" else None
        if kind == "custom" and speaker is None:
            raise ValueError(f"Unknown Qwen3 speaker '{req.voice}'. Available: {self.speakers}")

        chunks = chunk_text(req.text, settings.max_chunk_chars)
        if not chunks:
            raise ValueError("empty input text")
        loop = asyncio.get_running_loop()
        jobs = []
        for c in chunks:
            job = _Job(kind=kind, text=c, language=language, speaker=speaker,
                       instruct=req.instructions, clone_key=req.clone_key,
                       ref_audio=req.ref_audio, ref_text=req.ref_text,
                       future=loop.create_future())
            jobs.append(job)
            self._queue.put_nowait(job)  # type: ignore[union-attr]
        wavs = await asyncio.gather(*(j.future for j in jobs))
        audio = concat(list(wavs), self.sample_rate)
        if req.speed and abs(req.speed - 1.0) > 1e-3:
            audio = await loop.run_in_executor(None, change_speed, audio, self.sample_rate, req.speed)
        return SynthResult(audio=audio, sample_rate=self.sample_rate)

    async def synthesize_many(self, reqs: list[SynthRequest]) -> list[SynthResult | Exception]:
        # Submitting concurrently lets the micro-batcher fuse them into GPU batches.
        return list(await asyncio.gather(*(self.synthesize(r) for r in reqs), return_exceptions=True))

    # ------------------------------------------------------------------ batching
    async def _batch_loop(self) -> None:
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        while True:
            first = await self._queue.get()
            batch = [first]
            deadline = loop.time() + settings.batch_wait_ms / 1000
            while len(batch) < settings.max_batch_size * 4:
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            groups: OrderedDict[tuple, list[_Job]] = OrderedDict()
            for j in batch:
                groups.setdefault(j.group, []).append(j)
            for jobs in groups.values():
                for i in range(0, len(jobs), settings.max_batch_size):
                    part = jobs[i : i + settings.max_batch_size]
                    try:
                        wavs = await loop.run_in_executor(self._executor, self._run_batch, part)
                        for j, w in zip(part, wavs):
                            if not j.future.done():
                                j.future.set_result(w)
                    except Exception as e:  # noqa: BLE001
                        log.exception("Qwen3 batch failed (%d items)", len(part))
                        for j in part:
                            if not j.future.done():
                                j.future.set_exception(e)

    def _clone_prompt(self, job: _Job):
        model = self.models["base"]
        key = job.clone_key
        if key and key in self._prompt_cache:
            self._prompt_cache.move_to_end(key)
            return self._prompt_cache[key]
        if job.ref_audio is None:
            raise ValueError("reference audio missing for voice clone")
        prompt = model.create_voice_clone_prompt(  # type: ignore[attr-defined]
            ref_audio=job.ref_audio,
            ref_text=job.ref_text or None,
            x_vector_only_mode=not bool(job.ref_text),
        )[0]
        if key:
            self._prompt_cache[key] = prompt
            while len(self._prompt_cache) > 128:
                self._prompt_cache.popitem(last=False)
        return prompt

    def invalidate_clone(self, key_prefix: str) -> None:
        for k in [k for k in self._prompt_cache if k.startswith(key_prefix)]:
            self._prompt_cache.pop(k, None)

    def _run_batch(self, jobs: list[_Job]) -> list[np.ndarray]:
        import torch

        kind = jobs[0].kind
        texts = [j.text for j in jobs]
        langs = [j.language for j in jobs]
        t0 = time.time()
        with torch.inference_mode():
            if kind == "custom":
                kwargs = dict(text=texts, language=langs, speaker=[j.speaker for j in jobs])
                instructs = [j.instruct or "" for j in jobs]
                if any(instructs):
                    kwargs["instruct"] = instructs
                wavs, sr = self.models["custom"].generate_custom_voice(**kwargs)  # type: ignore[attr-defined]
            elif kind == "design":
                wavs, sr = self.models["design"].generate_voice_design(  # type: ignore[attr-defined]
                    text=texts, language=langs, instruct=[j.instruct for j in jobs])
            else:
                prompts = [self._clone_prompt(j) for j in jobs]
                wavs, sr = self.models["base"].generate_voice_clone(  # type: ignore[attr-defined]
                    text=texts, language=langs, voice_clone_prompt=prompts)
        self.sample_rate = int(sr)
        log.info("qwen3 %s batch=%d took %.2fs", kind, len(jobs), time.time() - t0)
        return [to_float32(w) for w in wavs]
