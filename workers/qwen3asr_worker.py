"""Qwen3-ASR worker (Apache-2.0): speech to text, and word times with Qwen3-ForcedAligner. Runs in the `qwen3asr`
env, one process per model size."""
from __future__ import annotations

import logging
import os
import time
import unicodedata

import soundfile as sf

from common import WorkerEngine, asr_language, move_off_gpu, move_to_gpu, serve

log = logging.getLogger("worker")

MODELS = {"qwen3-asr": "Qwen/Qwen3-ASR-1.7B", "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B"}
ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
MAX_NEW_TOKENS = 4096       # far more than anyone says in one piece (WorkerSpec.piece_seconds)

LANGUAGES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic", "de": "German", "fr": "French",
    "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}
CODES = {name.lower(): code for code, name in LANGUAGES.items()}
ALIGNED = ("zh", "yue", "en", "ja", "ko", "de", "fr", "es", "it", "pt", "ru")       # languages of the aligner


def with_punctuation(text: str, words: list) -> list[list]:
    """The aligner keeps only letters, digits and '. Cut the transcript before each word it timed instead."""
    kept = [i for i, c in enumerate(text) if c == "'" or unicodedata.category(c)[0] in "LN"]
    letters = "".join(text[i] for i in kept)
    found, at = [], 0
    for w in words:
        i = letters.find(w.text, at, at + len(w.text) + 20)
        if i >= 0:                  # not found: its text joins the word before
            found.append((kept[i], w.start_time, w.end_time))
            at = i + len(w.text)
    starts = []
    for i, _, _ in found:           # a word takes the space and the opening quote or bracket before it
        while i and (text[i - 1] in "\"'“‘«([（「『【¿¡" and (i == 1 or text[i - 2].isspace() or not text[i - 1].isascii())):
            i -= 1
        while i and text[i - 1].isspace():
            i -= 1
        starts.append(i)
    if starts:
        starts[0] = 0
    return [[text[a:b], t0, t1] for a, b, (_, t0, t1) in zip(starts, [*starts[1:], len(text)], found)]


class Qwen3ASR(WorkerEngine):
    name = os.environ["WORKER_ENGINE"]
    aligner = None              # loaded when first needed
    _away: list | None = None   # the one of the two models that is not in use, in system memory
    _aligning = False

    def load(self) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        self.model = Qwen3ASRModel.from_pretrained(MODELS[self.name], device_map="cuda:0", dtype=torch.bfloat16,
                                                   attn_implementation="sdpa", max_new_tokens=MAX_NEW_TOKENS)
        # Two savings that do not change the result; together about 2 GB less for a 5-minute recording.
        thinker = self.model.model.thinker
        thinker.audio_tower.conv_chunksize = 16      # seconds of audio per convolution call; default: 500
        # Only the scores of the last position pick the next token; the model computes them for all.
        thinker.lm_head.register_forward_pre_hook(lambda _module, args: (args[0][:, -1:],))

    def _use(self, aligning: bool) -> None:
        """Only one of the two models is on the GPU at a time."""
        if aligning == self._aligning:
            return
        old, new = (self.aligner, self.model) if self._aligning else (self.model, self.aligner)
        moved = move_off_gpu(old)
        try:
            if new is None:
                new = self.aligner = self._load_aligner()
            else:
                move_to_gpu(self._away)
        except Exception:           # the GPU is full, or the download failed: go back to how it was
            try:
                move_off_gpu(new)
                move_to_gpu(moved)
            except Exception:       # noqa: BLE001
                log.exception("the model is only partly on the GPU; stopping, to start clean")
                os._exit(1)
            raise
        self._away, self._aligning = moved, aligning

    @staticmethod
    def _load_aligner():
        import torch
        from qwen_asr import Qwen3ForcedAligner

        aligner = Qwen3ForcedAligner.from_pretrained(ALIGNER, device_map="cuda:0", dtype=torch.bfloat16,
                                                     attn_implementation="sdpa")
        aligner.model.thinker.audio_tower.conv_chunksize = 16      # as above
        return aligner

    def park(self) -> None:
        if not self._aligning:
            return super().park()
        # The next request starts with the other model, so that is the one to bring back.
        self._parked, self._away, self._onnx = self._away, move_off_gpu(self.aligner), []
        self._aligning = False

    def synth(self, item: dict) -> dict:
        code = asr_language(item.get("language"), LANGUAGES)
        if item.get("align") and code not in ALIGNED:       # one odd piece must not fail the whole recording
            code = item.get("main_language")
        if item.get("timestamps") and code and code not in ALIGNED:
            raise ValueError(f"no timestamps for the language '{code}' with this model. It has them for "
                             f"{list(ALIGNED)}; plain text works for the others")
        t0 = time.time()
        wav, sr = sf.read(item["audio"], start=item["start"], stop=item["stop"], dtype="float32")
        if text := item.get("align"):
            self._use(True)
            words = self.aligner.align((wav, sr), text, LANGUAGES[code])[0]
            log.info("aligned %.0fs of audio in %.2fs", len(wav) / sr, time.time() - t0)
            return {"text": text, "language": code, "words": with_punctuation(text, words)}
        self._use(False)
        out = self.model.transcribe((wav, sr), language=LANGUAGES[code] if code else None)[0]
        log.info("transcribed %.0fs of audio in %.2fs", len(wav) / sr, time.time() - t0)
        return {"text": out.text.strip(), "language": CODES.get(out.language.lower())}


if __name__ == "__main__":
    serve(Qwen3ASR())
