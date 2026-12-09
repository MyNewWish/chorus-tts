"""Chatterbox worker (Resemble AI, MIT). Runs in /opt/envs/chatterbox.

CHATTERBOX_VARIANT: multilingual (default, 23 languages) | english | turbo
options: exaggeration (0.5), cfg_weight (0.5), temperature (0.8), seed
"""
from __future__ import annotations

import os

from common import WorkerEngine, guess_lang, iso_lang, serve

MTL_LANGS = ["ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no",
             "pl", "pt", "ru", "sv", "sw", "tr", "zh"]


class Chatterbox(WorkerEngine):
    name = "chatterbox"

    def __init__(self) -> None:
        self.variant = os.getenv("CHATTERBOX_VARIANT", "multilingual").lower()
        self.model = None

    def load(self) -> None:
        if self.variant == "english":
            from chatterbox.tts import ChatterboxTTS
            self.model = ChatterboxTTS.from_pretrained(device="cuda")
        elif self.variant == "turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS
            self.model = ChatterboxTurboTTS.from_pretrained(device="cuda")
        else:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            import inspect

            kwargs = {"device": "cuda"}
            if "t3_model" in inspect.signature(ChatterboxMultilingualTTS.from_pretrained).parameters:
                kwargs["t3_model"] = "v3"  # newer releases ship a v3 multilingual checkpoint
            self.model = ChatterboxMultilingualTTS.from_pretrained(**kwargs)

    def synth(self, item: dict):
        import torch

        opts = item.get("options") or {}
        if "seed" in opts:
            torch.manual_seed(int(opts["seed"]))
        kw = {k: float(opts[k]) for k in ("exaggeration", "cfg_weight", "temperature", "top_p", "min_p",
                                          "repetition_penalty") if k in opts}
        if item.get("ref_audio"):
            kw["audio_prompt_path"] = item["ref_audio"]
        elif self.variant == "turbo":
            raise ValueError("chatterbox turbo requires a reference voice (clone)")
        if self.variant == "multilingual":
            lang = iso_lang(item.get("language")) or guess_lang(item["text"])
            if lang not in MTL_LANGS:
                raise ValueError(f"chatterbox: unsupported language '{lang}'. Supported: {MTL_LANGS}")
            kw["language_id"] = lang
        with torch.inference_mode():
            wav = self.model.generate(item["text"], **kw)
        return wav, self.model.sr

    def voices(self) -> list[dict]:
        return [{"id": "default", "name": "Chatterbox default voice",
                 "description": "Built-in voice; pass reference_audio or a saved voice to clone. "
                                "Languages: " + ",".join(MTL_LANGS)}]


if __name__ == "__main__":
    serve(Chatterbox())
