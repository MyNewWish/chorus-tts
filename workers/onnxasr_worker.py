"""Speech to text on the CPU with onnx-asr (MIT). Runs in the `onnxasr` env, one process per model."""
from __future__ import annotations

import logging
import os
import time

import soundfile as sf

from common import WorkerEngine, asr_language, serve

log = logging.getLogger("worker")

EUROPEAN = ("en", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl",
            "pt", "ro", "ru", "sk", "sl", "sv", "uk")
MODELS = {          # engine: (repository, languages, whether the model can be told the language)
    "parakeet": ("istupakov/parakeet-tdt-0.6b-v3-onnx", EUROPEAN, False),
    "sensevoice": ("istupakov/sensevoice-small-onnx", ("zh", "yue", "en", "ja", "ko"), True),
    "cohere-nano": ("istupakov/cohere-transcribe-2.0-nano-onnx",
                    ("en", "ar", "de", "el", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"), True),
}
MIN_SAMPLES = 1600          # the library rejects less than 0.1 s


class OnnxASR(WorkerEngine):
    name = os.environ["WORKER_ENGINE"]

    def load(self) -> None:
        import onnx_asr
        import onnxruntime

        repo, self.languages, self.takes_language = MODELS[self.name]
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = int(os.getenv("ASR_CPU_THREADS", "4"))
        model = onnx_asr.load_model(repo, quantization="int8", sess_options=options, providers=["CPUExecutionProvider"])
        self.model = model.with_timestamps()

    def synth(self, item: dict) -> dict:
        language = asr_language(item.get("language"), self.languages)
        t0 = time.time()
        wav, sr = sf.read(item["audio"], start=item["start"], stop=item["stop"], dtype="float32")
        if len(wav) < MIN_SAMPLES:
            return {"text": "", "language": None, "words": []}
        out = self.model.recognize(wav, sample_rate=sr, **({"language": language} if self.takes_language else {}))
        log.info("transcribed %.0fs of audio in %.2fs", len(wav) / sr, time.time() - t0)
        heard = out.language if out.language in self.languages else None
        res = {"text": out.text.strip(), "language": (language or heard) if out.text.strip() else None}
        if item.get("timestamps"):
            starts = out.timestamps or []
            ends = out.end_timestamps or [min(a + 0.5, b) for a, b in zip(starts, [*starts[1:], len(wav) / sr])]
            res["words"] = [[t, float(a), float(b)] for t, a, b in zip(out.tokens or [], starts, ends)]
        return res


if __name__ == "__main__":
    serve(OnnxASR())
