"""Persistent library of cloned voices (reference clip + transcript)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import decode_audio

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
REF_SR = 24000
MAX_REF_SECONDS = 30


class VoiceStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, name: str) -> Path:
        if not NAME_RE.match(name):
            raise ValueError("voice name must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
        return self.root / name

    def exists(self, name: str) -> bool:
        try:
            return (self._dir(name) / "meta.json").exists()
        except ValueError:
            return False

    def create(self, name: str, audio_bytes: bytes, ref_text: str | None = None,
               language: str | None = None, description: str | None = None,
               overwrite: bool = False) -> dict:
        d = self._dir(name)
        if d.exists() and not overwrite:
            raise FileExistsError(f"voice '{name}' already exists")
        wav, sr = decode_audio(audio_bytes, REF_SR)
        if len(wav) < sr * 1:
            raise ValueError("reference audio must be at least 1 second (3-10s recommended)")
        wav = wav[: sr * MAX_REF_SECONDS]
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / "ref.wav", wav, sr, subtype="PCM_16")
        meta = {
            "name": name,
            "ref_text": (ref_text or "").strip() or None,
            "language": language,
            "description": description,
            "duration": round(len(wav) / sr, 2),
            "created": int(time.time()),
            "sha": hashlib.sha256(wav.tobytes()).hexdigest()[:16],
        }
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
        return meta

    def clip(self, name: str) -> Path:
        return self._dir(name) / "ref.wav"

    def set_auto_text(self, name: str, meta: dict, text: str) -> dict:
        """Store a transcript that an engine made, unless the voice was replaced or deleted meanwhile."""
        if not self.exists(name) or self.meta(name) != meta:
            return meta
        meta = {**meta, "ref_text": text, "ref_text_auto": True}
        (self._dir(name) / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
        return meta

    def get(self, name: str) -> tuple[dict, tuple[np.ndarray, int]]:
        d = self._dir(name)
        meta = json.loads((d / "meta.json").read_text("utf-8"))
        wav, sr = sf.read(d / "ref.wav", dtype="float32")
        return meta, (wav, sr)

    def meta(self, name: str) -> dict:
        return json.loads((self._dir(name) / "meta.json").read_text("utf-8"))

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.root.iterdir()):
            m = p / "meta.json"
            if m.exists():
                out.append(json.loads(m.read_text("utf-8")))
        return out

    def delete(self, name: str) -> bool:
        d = self._dir(name)
        if not d.exists():
            return False
        shutil.rmtree(d)
        return True
