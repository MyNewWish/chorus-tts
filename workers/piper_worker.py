"""Piper worker (ONNX, CPU, GPL-3.0). Runs in /opt/envs/piper.

Voices (e.g. en_US-lessac-medium) are downloaded on first use into $DATA_DIR/piper.
options: speaker_id, noise_scale, noise_w_scale, volume
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request

import numpy as np

from common import DATA_DIR, WorkerEngine, serve

VOICE_DIR = os.path.join(DATA_DIR, "piper")
DEFAULT_VOICE = os.getenv("PIPER_DEFAULT_VOICE", "en_US-lessac-medium")
HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

try:  # piper-tts >= 1.9 renamed the module
    import piper_tts as piper  # type: ignore
except ImportError:  # pragma: no cover
    import piper  # type: ignore


class Piper(WorkerEngine):
    name = "piper"

    def __init__(self) -> None:
        self.loaded: dict[str, object] = {}
        self.lock = threading.Lock()
        self._catalog: dict | None = None

    def catalog(self) -> dict:
        if self._catalog is None:
            cache = os.path.join(VOICE_DIR, "voices.json")
            os.makedirs(VOICE_DIR, exist_ok=True)
            if not os.path.exists(cache) or time.time() - os.path.getmtime(cache) > 7 * 86400:
                try:
                    urllib.request.urlretrieve(f"{HF}/voices.json", cache)
                except Exception as e:  # noqa: BLE001
                    print("piper catalog download failed:", e, flush=True)
            self._catalog = json.load(open(cache, encoding="utf-8")) if os.path.exists(cache) else {}
        return self._catalog

    def _voice(self, name: str):
        if name in self.loaded:
            return self.loaded[name]
        onnx = os.path.join(VOICE_DIR, f"{name}.onnx")
        if not os.path.exists(onnx):
            entry = self.catalog().get(name)
            if not entry:
                raise ValueError(f"unknown piper voice '{name}' (see /v1/audio/voices?engine=piper)")
            for rel in entry["files"]:
                if rel.endswith((".onnx", ".onnx.json")):
                    dst = os.path.join(VOICE_DIR, os.path.basename(rel))
                    urllib.request.urlretrieve(f"{HF}/{rel}", dst + ".part")
                    os.replace(dst + ".part", dst)
        v = piper.PiperVoice.load(onnx)
        self.loaded[name] = v
        return v

    def load(self) -> None:
        self._voice(DEFAULT_VOICE)

    def synth(self, item: dict):
        opts = item.get("options") or {}
        with self.lock:
            voice = self._voice(item.get("voice") or DEFAULT_VOICE)
        cfg_kw = {"length_scale": 1.0 / float(item.get("speed") or 1.0)}
        for k in ("speaker_id", "noise_scale", "noise_w_scale", "volume"):
            if k in opts:
                cfg_kw[k] = opts[k]
        cfg = piper.SynthesisConfig(**cfg_kw)
        chunks = list(voice.synthesize(item["text"], syn_config=cfg))
        if not chunks:
            raise RuntimeError("piper produced no audio")
        return np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate, True

    def voices(self) -> list[dict]:
        out = []
        for key, v in sorted(self.catalog().items()):
            lang = v.get("language", {})
            out.append({"id": key, "name": v.get("name", key), "language": lang.get("code"),
                        "description": f"{lang.get('name_english', '')} quality={v.get('quality')}"
                                       f" speakers={v.get('num_speakers', 1)}"})
        return out or [{"id": DEFAULT_VOICE, "name": DEFAULT_VOICE, "language": "en_US"}]


if __name__ == "__main__":
    serve(Piper())
