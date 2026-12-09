"""Microsoft Edge online TTS (needs internet, no GPU, no cloning)."""
from __future__ import annotations

import asyncio
import logging
import time

from ..audio import decode_audio
from ..config import settings
from .base import Engine, SynthRequest, SynthResult, VoiceInfo

log = logging.getLogger("chorus-tts.edge")

OPENAI_VOICE_MAP = {
    "alloy": "en-US-AvaMultilingualNeural", "ash": "en-US-AndrewMultilingualNeural",
    "ballad": "en-GB-RyanNeural", "coral": "en-US-EmmaMultilingualNeural",
    "echo": "en-US-BrianMultilingualNeural", "fable": "en-GB-SoniaNeural",
    "onyx": "en-US-ChristopherNeural", "nova": "en-US-JennyNeural",
    "sage": "en-US-AriaNeural", "shimmer": "en-US-MichelleNeural",
    "verse": "en-US-GuyNeural",
}


class EdgeEngine(Engine):
    name = "edge"
    license = "Microsoft online service"
    description = "Microsoft Edge neural voices (online); language follows the voice locale"
    dynamic_languages = True

    def __init__(self) -> None:
        self._sem = asyncio.Semaphore(settings.edge_concurrency)
        self._voices_cache: tuple[float, list[dict]] | None = None

    def default_voice(self) -> str:
        return settings.edge_default_voice

    def map_openai_voice(self, voice: str) -> str | None:
        return OPENAI_VOICE_MAP.get(voice.lower())

    async def _raw_voices(self) -> list[dict]:
        import edge_tts

        if self._voices_cache and time.time() - self._voices_cache[0] < 3600:
            return self._voices_cache[1]
        voices = await edge_tts.list_voices()
        self._voices_cache = (time.time(), voices)
        return voices

    async def resolve_voice(self, voice: str | None, language: str | None) -> str:
        if not voice:
            if language and not language.lower().startswith("en"):
                try:
                    lang = language.lower()
                    for v in await self._raw_voices():
                        if v["Locale"].lower().startswith(lang):
                            return v["ShortName"]
                except Exception:  # noqa: BLE001
                    pass
            return self.default_voice()
        return self.map_openai_voice(voice) or voice

    async def synthesize(self, req: SynthRequest) -> SynthResult:
        if req.ref_audio is not None or req.clone_key:
            raise ValueError("Edge TTS does not support voice cloning; use model 'qwen3-tts'")
        import edge_tts

        voice = await self.resolve_voice(req.voice, req.language)
        pct = round(((req.speed or 1.0) - 1.0) * 100)
        rate = f"{'+' if pct >= 0 else ''}{pct}%"
        async with self._sem:
            comm = edge_tts.Communicate(req.text, voice, rate=rate)
            buf = bytearray()
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    buf.extend(chunk["data"])
        if not buf:
            raise RuntimeError("Edge TTS returned no audio")
        audio, sr = await asyncio.get_running_loop().run_in_executor(None, decode_audio, bytes(buf), 24000)
        return SynthResult(audio=audio, sample_rate=sr)

    async def synthesize_many(self, reqs: list[SynthRequest]) -> list[SynthResult | Exception]:
        return list(await asyncio.gather(*(self.synthesize(r) for r in reqs), return_exceptions=True))

    async def list_voices(self) -> list[VoiceInfo]:
        try:
            raw = await self._raw_voices()
        except Exception as e:  # noqa: BLE001
            log.warning("edge list_voices failed: %s", e)
            return []
        return [
            VoiceInfo(id=v["ShortName"], engine=self.name, name=v.get("FriendlyName", v["ShortName"]),
                      language=v.get("Locale"), gender=(v.get("Gender") or "").lower() or None)
            for v in raw
        ]
