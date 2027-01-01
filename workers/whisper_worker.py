"""Whisper (MIT) with faster-whisper: speech to text. Runs in the `whisper` env, one process per model."""
from __future__ import annotations

import ctypes
import logging
import os
import time
from pathlib import Path

import soundfile as sf

from common import WorkerEngine, asr_language, serve

log = logging.getLogger("worker")

MODELS = {          # engine: (repository, device)
    "whisper-turbo": ("deepdml/faster-whisper-large-v3-turbo-ct2", "cuda"),
    "whisper-large-v3": ("Systran/faster-whisper-large-v3", "cuda"),
    "whisper-small": ("Systran/faster-whisper-small", "cpu"),
}


def word_times(words) -> list[list]:
    """The words of one segment. The filter cuts silence out, and the first word after it is then often
    placed before the silence; put it right before the second word."""
    out = [[w.word, float(w.start), float(w.end)] for w in words]
    if len(out) > 1 and out[1][1] - out[0][2] > 1:
        length = min(out[0][2] - out[0][1], 0.3)
        out[0][1:] = [out[1][1] - length, out[1][1]]
    return out


class Whisper(WorkerEngine):
    name = os.environ["WORKER_ENGINE"]

    def load(self) -> None:
        from faster_whisper import WhisperModel

        repo, device = MODELS[self.name]
        if device == "cuda":        # from the nvidia-cublas wheel; ctranslate2 looks it up by name
            import nvidia.cublas.lib as cublas

            for lib in ("libcublasLt.so.12", "libcublas.so.12"):
                ctypes.CDLL(str(Path(next(iter(cublas.__path__))) / lib), mode=ctypes.RTLD_GLOBAL)
        self.model = WhisperModel(repo, device=device, compute_type="float16" if device == "cuda" else "int8",
                                  cpu_threads=int(os.getenv("ASR_CPU_THREADS", "4")))
        # The library also lists languages that came with later models than this one.
        self.languages = [x for x in self.model.supported_languages
                          if self.model.hf_tokenizer.token_to_id(f"<|{x}|>") is not None]

    def park(self) -> None:
        self.model.model.unload_model(to_cpu=True)

    def unpark(self) -> None:
        self.model.model.load_model()

    def synth(self, item: dict) -> dict:
        language = asr_language(item.get("language"), self.languages)
        timestamps = bool(item.get("timestamps"))
        t0 = time.time()
        wav, sr = sf.read(item["audio"], start=item["start"], stop=item["stop"], dtype="float32")
        # The filter skips parts without speech, where Whisper invents text. Its own earlier text as
        # context makes it repeat itself.
        segments, info = self.model.transcribe(wav, language=language, vad_filter=True, word_timestamps=timestamps,
                                               condition_on_previous_text=False)
        segments = list(segments)       # the work happens here
        log.info("transcribed %.0fs of audio in %.2fs", len(wav) / sr, time.time() - t0)
        text = "".join(s.text for s in segments).strip()
        res = {"text": text, "language": info.language if text else None}
        if timestamps:
            res["words"] = [w for s in segments for w in word_times(s.words or [])]
        return res


if __name__ == "__main__":
    serve(Whisper())
