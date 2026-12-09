"""F5-TTS worker (code MIT, pretrained weights CC-BY-NC). Runs in /opt/envs/f5.

Always clones a reference voice; presets are the package's example clips.
Without a transcript the reference is transcribed with Whisper (extra VRAM).
options: nfe_step (32), cfg_strength (2), sway_sampling_coef (-1), seed, remove_silence
"""
from __future__ import annotations

import os

from common import WorkerEngine, serve

MODEL = os.getenv("F5_MODEL", "F5TTS_v1_Base")
PRESETS = {
    "basic_en": ("infer/examples/basic/basic_ref_en.wav", "Some call me nature, others call me mother nature.", "en"),
    "basic_zh": ("infer/examples/basic/basic_ref_zh.wav", "对，这就是我，万人敬仰的太乙真人。", "zh"),
}
ALIASES = {"default": "basic_en"}


class F5(WorkerEngine):
    name = "f5"

    def load(self) -> None:
        from f5_tts.api import F5TTS

        self.tts = F5TTS(model=MODEL, device="cuda")

    def _preset(self, voice: str | None) -> tuple[str, str]:
        from importlib.resources import files

        v = ALIASES.get(voice or "default", voice or "default")
        if v not in PRESETS:
            raise ValueError(f"unknown f5 voice '{voice}'. Available: {list(PRESETS)}")
        rel, text, _ = PRESETS[v]
        return str(files("f5_tts").joinpath(rel)), text

    def synth(self, item: dict):
        opts = item.get("options") or {}
        if item.get("ref_audio"):
            ref, ref_text = item["ref_audio"], item.get("ref_text") or ""
        else:
            ref, ref_text = self._preset(item.get("voice"))
        kw = {k: opts[k] for k in ("nfe_step", "cfg_strength", "sway_sampling_coef", "seed", "remove_silence")
              if k in opts}
        wav, sr, _ = self.tts.infer(ref_file=ref, ref_text=ref_text, gen_text=item["text"],
                                    speed=float(item.get("speed") or 1.0), show_info=lambda *a, **k: None, **kw)
        return wav, sr, True

    def voices(self) -> list[dict]:
        return [{"id": k, "name": k, "language": v[2], "description": "F5-TTS example reference voice"}
                for k, v in PRESETS.items()]


if __name__ == "__main__":
    serve(F5())
