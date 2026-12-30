"""Fun-CosyVoice3 worker (Alibaba, Apache-2.0). Runs in /opt/envs/cosyvoice with cwd /opt/src/CosyVoice.

Modes:
  * reference + transcript      -> inference_zero_shot
  * reference without transcript -> inference_cross_lingual
  * instructions (dialect, emotion, speed, ...) -> inference_instruct2 with the reference voice
"""
from __future__ import annotations

import os
import sys

from common import DATA_DIR, WorkerEngine, serve

REPO = os.getenv("COSYVOICE_REPO", "/opt/src/CosyVoice")
MODEL_ID = os.getenv("COSYVOICE_MODEL", "FunAudioLLM/Fun-CosyVoice3-0.5B-2512")
MODEL_DIR = os.path.join(DATA_DIR, "models", MODEL_ID.split("/")[-1])
SYS = "You are a helpful assistant."
END = "<|endofprompt|>"

PRESETS = {
    "zero_shot_prompt": ("asset/zero_shot_prompt.wav", "希望你以后能够做的比我还好呦。", "zh"),
    "cross_lingual_prompt": ("asset/cross_lingual_prompt.wav", None, None),
}


class CosyVoice(WorkerEngine):
    name = "cosyvoice3"

    def load(self) -> None:
        sys.path.insert(0, REPO)
        sys.path.insert(0, os.path.join(REPO, "third_party", "Matcha-TTS"))
        from huggingface_hub import snapshot_download

        snapshot_download(MODEL_ID, local_dir=MODEL_DIR)
        from cosyvoice.cli.cosyvoice import AutoModel

        self.model = AutoModel(model_dir=MODEL_DIR)

    def onnx_sessions(self):
        return [(self.model.frontend, "speech_tokenizer_session")]

    def synth(self, item: dict):
        import torch

        opts = item.get("options") or {}
        if "seed" in opts:
            torch.manual_seed(int(opts["seed"]))
        if item.get("ref_audio"):
            wav, ref_text = item["ref_audio"], item.get("ref_text")
        else:
            v = item.get("voice") or "zero_shot_prompt"
            if v not in PRESETS:
                raise ValueError(f"unknown cosyvoice3 voice '{v}'. Available: {list(PRESETS)}")
            path, ref_text, _ = PRESETS[v]
            wav = os.path.join(REPO, path)
        speed = float(item.get("speed") or 1.0)
        text = item["text"]
        if item.get("instructions"):
            gen = self.model.inference_instruct2(text, f"{SYS} {item['instructions']}{END}", wav,
                                                 stream=False, speed=speed)
        elif ref_text:
            gen = self.model.inference_zero_shot(text, f"{SYS}{END}{ref_text}", wav, stream=False, speed=speed)
        else:
            gen = self.model.inference_cross_lingual(f"{SYS}{END}{text}", wav, stream=False, speed=speed)
        parts = [out["tts_speech"].squeeze(0) for out in gen]
        if not parts:
            raise RuntimeError("CosyVoice returned no audio")
        return torch.cat(parts), self.model.sample_rate, True

    def voices(self) -> list[dict]:
        return [{"id": k, "name": k, "language": v[2], "description": "CosyVoice repo example prompt"}
                for k, v in PRESETS.items()]


if __name__ == "__main__":
    serve(CosyVoice())
