"""BreezyVoice worker (MediaTek Research "Breeze" TTS, Apache-2.0). Runs in /opt/envs/breezyvoice
with cwd /opt/src/BreezyVoice. Taiwanese Mandarin (zh-TW) zero-shot voice cloning built on CosyVoice,
with G2PW polyphone disambiguation. Inline bopomofo overrides are supported, e.g. "好[:ㄏㄠ3]".

Mirrors the repo's single_inference.py but returns audio instead of writing a file.
If no transcript is given for the reference clip, it is transcribed with Whisper (transformers).
"""
from __future__ import annotations

import os
import sys

from common import WorkerEngine, serve

REPO = os.getenv("BREEZYVOICE_REPO", "/opt/src/BreezyVoice")
MODEL_ID = os.getenv("BREEZYVOICE_MODEL", "MediaTek-Research/BreezyVoice-300M")
SAMPLE_RATE = 22050

PRESETS = {
    "example": ("data/example.wav",
                "在密碼學中，加密是將明文資訊改變為難以讀取的密文內容，使之不可讀的方法。"
                "只有擁有解密方法的對象,經由解密過程才能將密文還原為正常可讀的內容。"),
}


class BreezyVoice(WorkerEngine):
    name = "breezyvoice"

    def load(self) -> None:
        os.environ.setdefault("PYTHONUTF8", "1")
        sys.path.insert(0, REPO)
        sys.path.insert(0, os.path.join(REPO, "third_party", "Matcha-TTS"))
        import single_inference as si  # repo module; main() is guarded
        from g2pw import G2PWConverter

        self.si = si
        self.cosyvoice = si.CustomCosyVoice(MODEL_ID)
        self.g2pw = self._g2pw(G2PWConverter)
        self._prompt_cache: dict[str, tuple] = {}

    def onnx_sessions(self):
        return [(self.cosyvoice.frontend, "speech_tokenizer_session")]

    @staticmethod
    def _g2pw(converter_cls):
        """G2PW opens an onnxruntime session without `providers`, which onnxruntime-gpu rejects.
        Default such sessions to CPU (the polyphone model is small) while building the converter."""
        import onnxruntime as ort

        orig = ort.InferenceSession

        class _CPUDefault(orig):
            def __init__(self, *args, **kwargs):
                kwargs.setdefault("providers", ["CPUExecutionProvider"])
                super().__init__(*args, **kwargs)

        ort.InferenceSession = _CPUDefault
        try:
            return converter_cls()
        finally:
            ort.InferenceSession = orig

    def _prompt(self, wav_path: str, transcript: str | None):
        key = f"{wav_path}|{transcript or ''}"
        if key not in self._prompt_cache:
            si = self.si
            speech_16k = si.load_wav(wav_path, 16000)
            text = transcript or si.transcribe_audio(wav_path)
            text = self.cosyvoice.frontend.text_normalize_new(text, split=False)
            text = si.get_bopomofo_rare(text, self.g2pw)
            if len(self._prompt_cache) > 64:
                self._prompt_cache.clear()
            self._prompt_cache[key] = (speech_16k, text)
        return self._prompt_cache[key]

    def synth(self, item: dict):
        import torch

        opts = item.get("options") or {}
        if "seed" in opts:
            torch.manual_seed(int(opts["seed"]))
        if item.get("ref_audio"):
            wav, transcript = item["ref_audio"], item.get("ref_text")
        else:
            v = item.get("voice") or "example"
            if v not in PRESETS:
                raise ValueError(f"unknown breezyvoice voice '{v}'. Available: {list(PRESETS)}")
            rel, transcript = PRESETS[v]
            wav = os.path.join(REPO, rel)
        speech_16k, prompt_text = self._prompt(wav, transcript)
        content = self.cosyvoice.frontend.text_normalize_new(item["text"], split=False)
        content = self.si.get_bopomofo_rare(content, self.g2pw)
        out = self.cosyvoice.inference_zero_shot_no_normalize(content, prompt_text, speech_16k)
        return out["tts_speech"], SAMPLE_RATE

    def voices(self) -> list[dict]:
        return [{"id": k, "name": k, "language": "zh-TW", "description": "BreezyVoice repo example prompt"}
                for k in PRESETS]


if __name__ == "__main__":
    serve(BreezyVoice())
