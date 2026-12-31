"""Qwen3-ASR worker (Apache-2.0): speech to text. Runs in the `qwen3asr` env."""
from __future__ import annotations

import logging
import time

import soundfile as sf

from common import WorkerEngine, serve

log = logging.getLogger("worker")

MODEL = "Qwen/Qwen3-ASR-1.7B"
MAX_NEW_TOKENS = 4096       # far more than anyone says in one piece (PIECE_SECONDS in app/engines/worker.py)

LANGUAGES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic", "de": "German", "fr": "French",
    "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}
CODES = {name.lower(): code for code, name in LANGUAGES.items()}


def language_name(lang: str | None) -> str | None:
    """'en', 'en-US' or 'English' -> 'English'; None or 'auto' -> None (detect it)."""
    key = (lang or "auto").strip().lower().replace("_", "-")
    if key in ("", "auto"):
        return None
    code = CODES.get(key) or key.split("-")[0]
    if code not in LANGUAGES:
        raise ValueError(f"unsupported language '{lang}'. Use one of {list(LANGUAGES)}, or leave it out to detect it")
    return LANGUAGES[code]


class Qwen3ASR(WorkerEngine):
    name = "qwen3-asr"

    def load(self) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        self.model = Qwen3ASRModel.from_pretrained(MODEL, device_map="cuda:0", dtype=torch.bfloat16,
                                                   attn_implementation="sdpa", max_new_tokens=MAX_NEW_TOKENS)
        # Two savings that do not change the result; together about 2 GB less for a 5-minute recording.
        thinker = self.model.model.thinker
        thinker.audio_tower.conv_chunksize = 16      # seconds of audio per convolution call; default: 500
        # Only the scores of the last position pick the next token; the model computes them for all.
        thinker.lm_head.register_forward_pre_hook(lambda _module, args: (args[0][:, -1:],))

    def synth(self, item: dict) -> dict:
        language = language_name(item.get("language"))
        t0 = time.time()
        wav, sr = sf.read(item["audio"], start=item["start"], stop=item["stop"], dtype="float32")
        out = self.model.transcribe((wav, sr), language=language)[0]
        log.info("transcribed %.0fs of audio in %.2fs", len(wav) / sr, time.time() - t0)
        return {"text": out.text.strip(), "language": CODES.get(out.language.lower())}


if __name__ == "__main__":
    serve(Qwen3ASR())
