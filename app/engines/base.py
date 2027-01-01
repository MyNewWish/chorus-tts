from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class SynthRequest:
    text: str
    voice: str | None = None            # engine-specific preset voice / speaker
    language: str | None = None
    instructions: str | None = None     # style / emotion prompt
    speed: float = 1.0
    # Voice cloning. Either a stored voice or an ad-hoc reference.
    clone_key: str | None = None        # cache key for the clone prompt
    ref_audio: tuple[np.ndarray, int] | None = None
    ref_text: str | None = None
    voice_design: bool = False          # use the VoiceDesign model with `instructions`
    options: dict | None = None         # engine-specific knobs (exaggeration, emo_vector, ...)


@dataclass
class SynthResult:
    audio: np.ndarray  # float32: (samples,) mono, or (samples, channels) from sound engines
    sample_rate: int


@dataclass
class Word:
    text: str                           # with its punctuation, and the space before it if there is one
    start: float                        # seconds
    end: float


@dataclass
class Transcript:
    text: str
    language: str | None                # code of the spoken language; None when nothing was said or it is not known
    words: list[Word] | None = None     # only when asked for


@dataclass
class VoiceInfo:
    id: str
    engine: str
    name: str
    language: str | None = None
    gender: str | None = None
    description: str | None = None
    cloned: bool = False

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class Engine(ABC):
    name: str = "base"
    kind: str = "speech"                # speech | sound | asr
    supports_clone: bool = False
    uses_gpu: bool = False
    description: str = ""
    license: str = ""
    # Static list of supported language codes (BCP-47-ish). Engines whose
    # languages depend on the voice catalog (Edge, Piper) derive them from voices.
    languages: list[str] = []
    supports_instructions: bool = False
    dynamic_languages: bool = False

    async def get_languages(self) -> list[str]:
        if not self.dynamic_languages:
            return list(self.languages)
        langs = {v.language for v in await self.list_voices() if v.language}
        return sorted(langs)

    async def load(self) -> None:  # pragma: no cover - default no-op
        return None

    @abstractmethod
    async def synthesize(self, req: SynthRequest) -> SynthResult: ...

    async def synthesize_many(self, reqs: list[SynthRequest]) -> list[SynthResult | Exception]:
        """Default: run sequentially. GPU engines override with real batching."""
        out: list[SynthResult | Exception] = []
        for r in reqs:
            try:
                out.append(await self.synthesize(r))
            except Exception as e:  # noqa: BLE001
                out.append(e)
        return out

    @abstractmethod
    async def list_voices(self) -> list[VoiceInfo]: ...

    def default_voice(self) -> str | None:
        return None

    def map_openai_voice(self, voice: str) -> str | None:
        return None
