"""Kokoro-82M engine (fast, preset voices, no cloning)."""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..config import settings
from .base import Engine, SynthRequest, SynthResult, VoiceInfo

log = logging.getLogger("chorus-tts.kokoro")

SAMPLE_RATE = 24000

# Voice id prefix -> (lang_code, language, gender)
PREFIX = {
    "af": ("a", "en-US", "female"), "am": ("a", "en-US", "male"),
    "bf": ("b", "en-GB", "female"), "bm": ("b", "en-GB", "male"),
    "ef": ("e", "es", "female"), "em": ("e", "es", "male"),
    "ff": ("f", "fr", "female"),
    "hf": ("h", "hi", "female"), "hm": ("h", "hi", "male"),
    "if": ("i", "it", "female"), "im": ("i", "it", "male"),
    "jf": ("j", "ja", "female"), "jm": ("j", "ja", "male"),
    "pf": ("p", "pt-BR", "female"), "pm": ("p", "pt-BR", "male"),
    "zf": ("z", "zh", "female"), "zm": ("z", "zh", "male"),
}

FALLBACK_VOICES = [
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole",
    "af_nova", "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir",
    "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa", "bf_alice", "bf_emma",
    "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis", "ef_dora",
    "em_alex", "em_santa", "ff_siwis", "hf_alpha", "hf_beta", "hm_omega", "hm_psi", "if_sara",
    "im_nicola", "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo", "pf_dora",
    "pm_alex", "pm_santa", "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian",
    "zm_yunxi", "zm_yunxia", "zm_yunyang",
]

OPENAI_VOICE_MAP = {
    "alloy": "af_alloy", "ash": "am_adam", "ballad": "bm_lewis", "coral": "af_heart",
    "echo": "am_echo", "fable": "bm_fable", "onyx": "am_onyx", "nova": "af_nova",
    "sage": "af_sarah", "shimmer": "af_bella", "verse": "am_michael",
}


class KokoroEngine(Engine):
    name = "kokoro"
    uses_gpu = True
    license = "Apache-2.0"
    description = "Kokoro-82M: very fast preset voices; language follows the voice prefix"
    languages = sorted({v[1] for v in PREFIX.values()})

    def __init__(self) -> None:
        self._pipelines: dict[str, object] = {}
        self._model = None
        self._voices: list[str] = FALLBACK_VOICES
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kokoro")
        self._loaded = False
        self._lock = asyncio.Lock()

    def _load_sync(self) -> None:
        from kokoro import KModel

        self._model = KModel(repo_id=settings.kokoro_repo).to(settings.device).eval()
        try:
            from huggingface_hub import list_repo_files

            files = list_repo_files(settings.kokoro_repo)
            voices = sorted(f[len("voices/"):-3] for f in files if f.startswith("voices/") and f.endswith(".pt"))
            if voices:
                self._voices = voices
        except Exception as e:  # noqa: BLE001 - offline is fine
            log.info("Using built-in Kokoro voice list (%s)", e)
        self._pipeline("a")

    def _pipeline(self, lang_code: str):
        from kokoro import KPipeline

        if lang_code not in self._pipelines:
            self._pipelines[lang_code] = KPipeline(
                lang_code=lang_code, repo_id=settings.kokoro_repo, model=self._model)
        return self._pipelines[lang_code]

    async def load(self) -> None:
        async with self._lock:
            if not self._loaded:
                await asyncio.get_running_loop().run_in_executor(self._executor, self._load_sync)
                self._loaded = True

    def default_voice(self) -> str:
        return settings.kokoro_default_voice

    def map_openai_voice(self, voice: str) -> str | None:
        return OPENAI_VOICE_MAP.get(voice.lower())

    def resolve_voice(self, voice: str | None) -> str:
        if not voice:
            return self.default_voice()
        if voice in self._voices or "+" in voice or "," in voice:  # allow blends "af_bella,af_sky"
            return voice
        mapped = self.map_openai_voice(voice)
        if mapped:
            return mapped
        raise ValueError(f"Unknown Kokoro voice '{voice}'")

    def _synth_sync(self, text: str, voice: str, speed: float) -> np.ndarray:
        lang_code = PREFIX.get(voice.split(",")[0][:2], ("a",))[0]
        pipe = self._pipeline(lang_code)
        parts = []
        for result in pipe(text, voice=voice, speed=speed, split_pattern=r"\n+"):
            audio = result.audio if hasattr(result, "audio") else result[2]
            if audio is not None:
                parts.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
        if not parts:
            raise RuntimeError("Kokoro produced no audio")
        return np.concatenate(parts).astype(np.float32)

    async def synthesize(self, req: SynthRequest) -> SynthResult:
        if req.ref_audio is not None or req.clone_key:
            raise ValueError("Kokoro does not support voice cloning; use model 'qwen3-tts'")
        await self.load()
        voice = self.resolve_voice(req.voice)
        audio = await asyncio.get_running_loop().run_in_executor(
            self._executor, self._synth_sync, req.text, voice, req.speed or 1.0)
        return SynthResult(audio=audio, sample_rate=SAMPLE_RATE)

    async def list_voices(self) -> list[VoiceInfo]:
        out = []
        for v in self._voices:
            _, lang, gender = PREFIX.get(v[:2], (None, None, None))
            out.append(VoiceInfo(id=v, engine=self.name, name=v, language=lang, gender=gender))
        return out
