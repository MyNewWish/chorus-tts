"""Audio helpers: decoding inputs, encoding outputs, text chunking."""
from __future__ import annotations

import base64
import io
import re
import subprocess
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

FORMATS = {
    # name: (media type, ffmpeg args)
    "mp3": ("audio/mpeg", ["-f", "mp3", "-c:a", "libmp3lame", "-b:a", "128k"]),
    "opus": ("audio/ogg", ["-f", "ogg", "-c:a", "libopus", "-b:a", "64k"]),
    "aac": ("audio/aac", ["-f", "adts", "-c:a", "aac", "-b:a", "128k"]),
    "flac": ("audio/flac", ["-f", "flac"]),
    "wav": ("audio/wav", None),
    "pcm": ("audio/pcm", None),  # raw s16le mono 24 kHz, same as OpenAI
}
PCM_RATE = 24000


def media_type(fmt: str) -> str:
    return FORMATS[fmt][0]


def _ffmpeg(args: list[str], data: bytes) -> bytes:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *args],
        input=data,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='ignore')[:500]}")
    return proc.stdout


def to_float32(wav) -> np.ndarray:
    if hasattr(wav, "detach"):  # torch tensor
        wav = wav.detach().float().cpu().numpy()
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if wav.ndim > 1:
        wav = wav.mean(axis=0 if wav.shape[0] < wav.shape[-1] else -1)
    return wav


def decode_audio(data: bytes, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Decode any container ffmpeg understands into mono float32."""
    sr = target_sr or 24000
    raw = _ffmpeg(["-i", "pipe:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"], data)
    return np.frombuffer(raw, dtype=np.float32).copy(), sr


def to_asr_wav(src: Path, dst: Path, max_seconds: float) -> float:
    """Write the first audio track of an audio or video file as 16 kHz mono wav; returns its seconds.

    Reads a file, not a pipe: most mp4 files have their index at the end."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-protocol_whitelist", "file",
         "-t", str(max_seconds + 1), "-i", str(src), "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "wav", str(dst)],
        stdin=subprocess.DEVNULL, capture_output=True, check=False)
    seconds = sf.info(dst).duration if proc.returncode == 0 else 0
    if not seconds:
        raise ValueError("could not read any audio from the file")
    if seconds > max_seconds:
        raise ValueError(f"the recording is too long: at most {max_seconds:g} seconds are supported")
    return seconds


def change_speed(wav: np.ndarray, sr: int, speed: float) -> np.ndarray:
    if abs(speed - 1.0) < 1e-3:
        return wav
    # atempo accepts 0.5..100; chain for slower values
    filters, s = [], speed
    while s < 0.5:
        filters.append("atempo=0.5")
        s /= 0.5
    filters.append(f"atempo={s:.4f}")
    raw = _ffmpeg(
        ["-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
         "-filter:a", ",".join(filters), "-f", "f32le", "pipe:1"],
        wav.astype(np.float32).tobytes(),
    )
    return np.frombuffer(raw, dtype=np.float32).copy()


def encode_audio(wav: np.ndarray, sr: int, fmt: str) -> bytes:
    if fmt not in FORMATS:
        raise ValueError(f"Unsupported response_format '{fmt}'. Use one of {list(FORMATS)}")
    wav = np.clip(wav.astype(np.float32), -1.0, 1.0)  # (samples,) or (samples, channels)
    channels = wav.shape[1] if wav.ndim > 1 else 1
    if fmt == "wav":
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()
    pcm_in = ["-f", "f32le", "-ar", str(sr), "-ac", str(channels), "-i", "pipe:0"]
    if fmt == "pcm":
        return _ffmpeg([*pcm_in, "-ac", "1", "-ar", str(PCM_RATE), "-f", "s16le", "pipe:1"], wav.tobytes())
    args = FORMATS[fmt][1]
    if channels > 1 and "-b:a" in args:  # stereo sound effects need more than speech does
        args = [*args, "-b:a", "192k"]
    return _ffmpeg([*pcm_in, *args, "pipe:1"], wav.tobytes())


def concat(wavs: list[np.ndarray], sr: int, gap_ms: int = 120) -> np.ndarray:
    if len(wavs) == 1:
        return wavs[0]
    gap = np.zeros(int(sr * gap_ms / 1000), dtype=np.float32)
    out: list[np.ndarray] = []
    for i, w in enumerate(wavs):
        if i:
            out.append(gap)
        out.append(w.astype(np.float32))
    return np.concatenate(out)


async def load_audio_source(src: str, max_bytes: int = 30 * 1024 * 1024) -> bytes:
    """Accept base64 (optionally a data: URI) or an http(s) URL."""
    src = src.strip()
    if src.startswith(("http://", "https://")):
        try:
            async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
                r = await client.get(src)
                r.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise ValueError(f"could not download the audio: {e or type(e).__name__}") from e
        if len(r.content) > max_bytes:
            raise ValueError(f"audio too large (at most {max_bytes >> 20} MB)")
        return r.content
    if src.startswith("data:"):
        src = src.split(",", 1)[1]
    data = base64.b64decode(src, validate=False)
    if len(data) > max_bytes:
        raise ValueError(f"audio too large (at most {max_bytes >> 20} MB)")
    return data


_SENT_SPLIT = re.compile(r"(?<=[.!?;。！？；…])\s*|\n+")


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split long text on sentence boundaries into chunks of <= max_chars."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    chunks: list[str] = []
    cur = ""
    for s in sentences:
        while len(s) > max_chars:  # hard-split very long sentences on commas/spaces
            cut = max(s.rfind(",", 0, max_chars), s.rfind("，", 0, max_chars), s.rfind(" ", 0, max_chars))
            cut = cut if cut > max_chars // 3 else max_chars
            piece, s = s[: cut + 1].strip(), s[cut + 1 :].strip()
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(piece)
        if not s:
            continue
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip() if cur else s
    if cur:
        chunks.append(cur)
    return chunks
