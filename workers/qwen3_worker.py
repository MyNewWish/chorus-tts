"""Qwen3-TTS worker (Apache-2.0). Runs in the `core` env.

Up to three checkpoints, loaded on first use. Only the one in use is on the GPU:
  * custom - CustomVoice: 9 built-in speakers + natural-language style `instructions`
  * base   - Base: zero-shot voice cloning from a ~3 s reference clip
  * design - VoiceDesign: create a voice from a text description (1.7B only, QWEN_ENABLE_DESIGN)

Items of one call are batched per checkpoint, up to MAX_BATCH_SIZE at a time.
Settings (env): QWEN_MODELS (JSON kind -> repo id, set by the app), QWEN_DTYPE, QWEN_ATTN.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import OrderedDict

from common import WorkerEngine, move_off_gpu, move_to_gpu, serve

log = logging.getLogger("worker")

MODELS = json.loads(os.getenv("QWEN_MODELS", "{}"))
MAX_BATCH = int(os.getenv("MAX_BATCH_SIZE", "8"))
DEFAULT_SPEAKER = os.getenv("QWEN_DEFAULT_SPEAKER", "Ryan")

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
SPEAKERS = {
    "Vivian": ("Chinese", "female"), "Serena": ("Chinese", "female"),
    "Uncle_Fu": ("Chinese", "male"), "Dylan": ("Chinese (Beijing)", "male"),
    "Eric": ("Chinese (Sichuan)", "male"), "Ryan": ("English", "male"),
    "Aiden": ("English", "male"), "Ono_Anna": ("Japanese", "female"),
    "Sohee": ("Korean", "female"),
}


def norm_language(lang: str | None) -> str:
    if not lang:
        return "Auto"
    return LANG_MAP.get(lang.strip().lower().split("-")[0].split("_")[0], lang.strip().capitalize())


def resolve_speaker(voice: str | None) -> str:
    voice = voice or DEFAULT_SPEAKER
    for s in SPEAKERS:
        if s.lower() == voice.lower():
            return s
    if voice.lower() in OPENAI_VOICE_MAP:
        return OPENAI_VOICE_MAP[voice.lower()]
    raise ValueError(f"Unknown Qwen3 speaker '{voice}'. Available: {list(SPEAKERS)}")


class Qwen3(WorkerEngine):
    name = "qwen3"

    def __init__(self) -> None:
        self.models: dict[str, object] = {}
        self.active: str | None = None        # the checkpoint on the GPU
        self.moved: dict[str, list] = {}      # for the others: what to move back
        self.prompts: OrderedDict[tuple, object] = OrderedDict()

    def load(self) -> None:
        self._use("custom")

    def _use(self, kind: str):
        """Bring one checkpoint onto the GPU and move the others off it."""
        import torch

        if kind not in MODELS:
            raise ValueError("voice design is not enabled (set QWEN_ENABLE_DESIGN=true)" if kind == "design"
                             else f"no Qwen3-TTS '{kind}' model is configured")
        if self.active != kind:
            self.park()
        if kind not in self.models:
            from qwen_tts import Qwen3TTSModel

            t0 = time.time()
            self.models[kind] = Qwen3TTSModel.from_pretrained(
                MODELS[kind], device_map="cuda:0", dtype=getattr(torch, os.getenv("QWEN_DTYPE", "bfloat16")),
                attn_implementation=os.getenv("QWEN_ATTN", "sdpa"))
            log.info("loaded %s in %.1fs", MODELS[kind], time.time() - t0)
        elif self.active != kind:
            move_to_gpu(self.moved[kind])
        self.active = kind
        return self.models[kind]

    # Every synth call picks its own checkpoint, so coming back needs no work up front.
    def park(self) -> None:
        if self.active:
            kind, self.active = self.active, None
            self.moved[kind] = move_off_gpu(self.models[kind])

    def unpark(self) -> None:
        pass

    def _clone_prompt(self, model, item: dict):
        key = (item["ref_audio"], item.get("ref_text"))  # the path changes when a saved voice changes
        if key not in self.prompts:
            import soundfile as sf

            wav, sr = sf.read(item["ref_audio"], dtype="float32")
            self.prompts[key] = model.create_voice_clone_prompt(
                ref_audio=(wav, sr), ref_text=item.get("ref_text") or None,
                x_vector_only_mode=not item.get("ref_text"))[0]
            while len(self.prompts) > 128:
                self.prompts.popitem(last=False)
        self.prompts.move_to_end(key)
        return self.prompts[key]

    def _generate(self, kind: str, items: list[dict]) -> list[tuple]:
        import torch

        model = self._use(kind)
        t0 = time.time()
        kw = {"text": [it["text"] for it in items], "language": [norm_language(it.get("language")) for it in items]}
        instruct = [it.get("instructions") or "" for it in items]
        with torch.inference_mode():
            if kind == "custom":
                if any(instruct):
                    kw["instruct"] = instruct
                wavs, sr = model.generate_custom_voice(speaker=[it["speaker"] for it in items], **kw)
            elif kind == "design":
                wavs, sr = model.generate_voice_design(instruct=instruct, **kw)
            else:
                # One prompt per sample, so a batch may mix reference voices.
                wavs, sr = model.generate_voice_clone(
                    voice_clone_prompt=[self._clone_prompt(model, it) for it in items], **kw)
        log.info("qwen3 %s batch=%d took %.2fs", kind, len(items), time.time() - t0)
        return [(w, sr) for w in wavs]

    def synth_batch(self, items: list[dict]) -> list:
        out: list = [None] * len(items)
        groups: dict[str, list[int]] = {}
        for i, it in enumerate(items):
            try:
                if it.get("ref_audio"):
                    kind = "base"
                elif it.get("voice_design"):
                    kind = "design"
                    if not it.get("instructions"):
                        raise ValueError("voice design requires `instructions` describing the voice")
                else:
                    kind = "custom"
                    it["speaker"] = resolve_speaker(it.get("voice"))
                groups.setdefault(kind, []).append(i)
            except ValueError as e:
                out[i] = e
        for kind in sorted(groups, key=lambda k: k != self.active):  # the loaded checkpoint first
            idx = groups[kind]
            for a in range(0, len(idx), MAX_BATCH):
                part = idx[a:a + MAX_BATCH]
                try:
                    results = self._generate(kind, [items[i] for i in part])
                except Exception as e:  # noqa: BLE001
                    log.exception("qwen3 batch failed (%d items)", len(part))
                    results = [e] * len(part)
                for i, r in zip(part, results):
                    out[i] = r
        return out

    def voices(self) -> list[dict]:
        return [{"id": s, "name": s, "language": lang, "gender": gender,
                 "description": "Qwen3-TTS CustomVoice speaker; speaks all 10 supported languages"}
                for s, (lang, gender) in SPEAKERS.items()]


if __name__ == "__main__":
    serve(Qwen3())
