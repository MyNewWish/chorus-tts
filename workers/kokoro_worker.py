"""Kokoro-82M worker (Apache-2.0): fast preset voices, no cloning. Runs in the `core` env."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from common import WorkerEngine, serve

REPO = os.getenv("KOKORO_REPO", "hexgrad/Kokoro-82M")
DEFAULT_VOICE = os.getenv("KOKORO_DEFAULT_VOICE", "af_heart")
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

BUILTIN_VOICES = [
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


def voice_ids() -> list[str]:
    """Voices in the downloaded weights, or the known list before they are downloaded."""
    hub = Path(os.getenv("HF_HOME", "/data/hf")) / "hub" / ("models--" + REPO.replace("/", "--")) / "snapshots"
    return sorted({p.stem for p in hub.glob("*/voices/*.pt")}) or BUILTIN_VOICES


class Kokoro(WorkerEngine):
    name = "kokoro"

    def load(self) -> None:
        from kokoro import KModel

        self.model = KModel(repo_id=REPO).to("cuda").eval()
        self.pipelines: dict[str, object] = {}
        self.known = set(voice_ids())
        self._pipeline("a")

    def _pipeline(self, lang_code: str):
        from kokoro import KPipeline

        if lang_code not in self.pipelines:
            self.pipelines[lang_code] = KPipeline(lang_code=lang_code, repo_id=REPO, model=self.model)
        return self.pipelines[lang_code]

    def _voice(self, voice: str | None) -> str:
        voice = voice or DEFAULT_VOICE
        if voice in self.known or "," in voice:       # blends: "af_bella,af_sky"
            return voice
        if voice.lower() in OPENAI_VOICE_MAP:
            return OPENAI_VOICE_MAP[voice.lower()]
        raise ValueError(f"Unknown Kokoro voice '{voice}'")

    def synth(self, item: dict):
        voice = self._voice(item.get("voice"))
        pipe = self._pipeline(PREFIX.get(voice.split(",")[0][:2], ("a",))[0])
        parts = [r.audio.detach().cpu().numpy() for r in pipe(
            item["text"], voice=voice, speed=float(item.get("speed") or 1.0), split_pattern=r"\n+")
            if r.audio is not None]
        if not parts:
            raise RuntimeError("Kokoro produced no audio")
        return np.concatenate(parts), SAMPLE_RATE, True

    def voices(self) -> list[dict]:
        out = []
        for v in voice_ids():
            _, lang, gender = PREFIX.get(v[:2], (None, None, None))
            out.append({"id": v, "name": v, "language": lang, "gender": gender})
        return out


if __name__ == "__main__":
    serve(Kokoro())
