"""IndexTTS-2 worker (bilibili). Runs in /opt/envs/indextts with cwd /opt/src/index-tts.

Always clones a reference voice. Preset voices are the repo's example clips.
instructions -> emotion from text (use_emo_text). options: emo_vector [8 floats: happy, angry, sad,
afraid, disgusted, melancholic, surprised, calm], emo_alpha, temperature, top_p, top_k, seed.
"""
from __future__ import annotations

import glob
import os
import sys

from common import DATA_DIR, WorkerEngine, serve

REPO = os.getenv("INDEXTTS_REPO", "/opt/src/index-tts")
MODEL_ID = os.getenv("INDEXTTS_MODEL", "IndexTeam/IndexTTS-2")
MODEL_DIR = os.path.join(DATA_DIR, "models", MODEL_ID.split("/")[-1])
EXAMPLES = os.path.join(REPO, "examples")
DEFAULT_VOICE = os.getenv("INDEXTTS_DEFAULT_VOICE", "voice_01")


class IndexTTS(WorkerEngine):
    name = "indextts2"

    def load(self) -> None:
        sys.path.insert(0, REPO)
        from huggingface_hub import snapshot_download

        snapshot_download(MODEL_ID, local_dir=MODEL_DIR)
        try:
            from indextts.utils.examples_downloader import ensure_examples_available
            ensure_examples_available()
        except Exception as e:  # noqa: BLE001
            print("example voices unavailable:", e, flush=True)
        from indextts.infer_v2 import IndexTTS2

        self.tts = IndexTTS2(cfg_path=os.path.join(MODEL_DIR, "config.yaml"), model_dir=MODEL_DIR,
                             use_fp16=True, use_cuda_kernel=False, use_deepspeed=False)

    def _preset(self, voice: str | None) -> str:
        v = voice or DEFAULT_VOICE
        p = os.path.join(EXAMPLES, v if v.endswith(".wav") else v + ".wav")
        if os.path.basename(p) != os.path.basename(v if v.endswith(".wav") else v + ".wav") or not os.path.exists(p):
            raise ValueError(f"unknown indextts2 voice '{voice}'. Available: {[x['id'] for x in self.voices()]}")
        return p

    def synth(self, item: dict):
        import random

        import numpy as np
        import torch

        opts = item.get("options") or {}
        if "seed" in opts:
            torch.manual_seed(int(opts["seed"]))
            random.seed(int(opts["seed"]))
            np.random.seed(int(opts["seed"]))
        spk = item.get("ref_audio") or self._preset(item.get("voice"))
        kw = {k: opts[k] for k in ("temperature", "top_p", "top_k", "repetition_penalty") if k in opts}
        if opts.get("emo_vector"):
            kw["emo_vector"] = [float(x) for x in opts["emo_vector"]]
            kw["emo_alpha"] = float(opts.get("emo_alpha", 1.0))
        elif item.get("instructions"):
            kw.update(use_emo_text=True, emo_text=item["instructions"], emo_alpha=float(opts.get("emo_alpha", 0.6)))
        res = self.tts.infer(spk_audio_prompt=spk, text=item["text"], output_path=None, verbose=False, **kw)
        if res is None:
            raise RuntimeError("IndexTTS-2 returned no audio")
        sr, wav = res
        return wav, sr

    def voices(self) -> list[dict]:
        names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(EXAMPLES, "voice_*.wav")))
        if not names:  # examples are fetched on first load
            names = ["voice_01", "voice_07", "voice_09", "voice_12"]
        return [{"id": n, "name": n, "description": "IndexTTS-2 example reference voice"} for n in names]


if __name__ == "__main__":
    serve(IndexTTS())
