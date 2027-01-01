"""Audio helpers: decoding inputs, encoding outputs, text chunking."""
from __future__ import annotations

import asyncio
import base64
import io
import re
import shutil
import subprocess
from pathlib import Path
from typing import BinaryIO

import httpx
import numpy as np
import soundfile as sf

from .config import settings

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
ASR_RATE = 16000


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


async def join_video(files: list[Path], folder: Path) -> Path:
    """Put the picture and the sound, in one file or two, into one mp4 (mkv when mp4 cannot hold them), without
    encoding again. Cancelling stops ffmpeg."""
    for suffix in ("mp4", "mkv"):
        dst = folder / f"joined.{suffix}"
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        for f in files:
            cmd += ["-protocol_whitelist", "file", "-i", str(f)]
        for kind in "va":
            for i in range(len(files)):
                cmd += ["-map", f"{i}:{kind}:0?"]
        proc = await asyncio.create_subprocess_exec(
            *cmd, "-c", "copy", *(["-movflags", "+faststart"] if suffix == "mp4" else []), str(dst),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if await proc.wait() == 0:
                return dst
        finally:
            if proc.returncode is None:
                proc.kill()
    raise ValueError("could not read the downloaded video")


async def to_asr_wav(src: Path, dst: Path, max_seconds: float) -> float:
    """Write the first audio track of an audio or video file as 16 kHz mono wav; returns its seconds.

    Reads a file, not a pipe: most mp4 files have their index at the end. Cancelling stops ffmpeg."""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-protocol_whitelist", "file",
        "-t", str(max_seconds + 1), "-i", str(src), "-map", "0:a:0", "-ac", "1", "-ar", str(ASR_RATE), "-f", "wav", str(dst),
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        await proc.wait()
    finally:
        if proc.returncode is None:
            proc.kill()
    seconds = sf.info(dst).duration if proc.returncode == 0 else 0
    if not seconds:
        raise ValueError("could not read any audio from the file")
    if seconds > max_seconds:
        raise ValueError(f"the recording is too long: at most {max_seconds / 60:g} minutes are supported (ASR_MAX_MINUTES)")
    return seconds


def split_at_pauses(path: Path, max_seconds: float) -> list[tuple[int, int]]:
    """Cut a mono wav into pieces of at most max_seconds; returns their (first, last + 1) samples.

    Each cut is at the quietest moment of the last third of a piece. That is the middle of a pause, or
    without one the best gap between words. Reads one piece at a time: the file can be hours long."""
    with sf.SoundFile(path) as f:
        total, longest = f.frames, int(max_seconds * f.samplerate)
        step = f.samplerate // 100
        cuts = [0]
        while total - cuts[-1] > longest:
            first = cuts[-1] + longest * 2 // 3
            f.seek(first)
            wav = f.read(longest // 3, dtype="float32")
            power = np.square(wav[: len(wav) // step * step]).reshape(-1, step).mean(axis=1)
            # Quiet for half a second around the cut, and quietest at the cut itself.
            level = sum(np.log(np.convolve(power, np.ones(n) / n, "same") + 1e-9) for n in (50, 10))
            edge = 25                       # "same" pads with zeros, which look like silence
            cuts.append(first + (edge + int(np.argmin(level[edge:-edge]))) * step)
    return list(zip(cuts, [*cuts[1:], total]))


# Scripts written without spaces: Thai, Lao, Khmer, Burmese, Japanese, Chinese and full-width punctuation.
NO_SPACES = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]")


def join_text(parts: list[str]) -> str:
    """Join the transcripts of consecutive pieces, with a space where the script uses spaces."""
    out = ""
    for p in filter(None, parts):
        out += p if not out or NO_SPACES.match(out[-1]) or NO_SPACES.match(p) else f" {p}"
    return out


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


def own_file(link: str) -> Path | None:
    """The file behind a /files/ link that this server gave out. It is read from disk, because the address that
    clients use often does not work inside the container."""
    m = re.fullmatch(r"(https?://[^/]+)?/files/([0-9a-f]{32}\.\w+)", link.strip())
    if not m:
        return None
    path = settings.outputs_dir / m[2]
    if path.is_file():
        return path
    if not m[1] or m[1] == settings.public_base_url:
        raise ValueError("this file is no longer on the server; generated files are deleted after a while")
    return None


async def fetch_audio_source(src: str, out: BinaryIO, max_bytes: int) -> None:
    """Write base64 (optionally a data: URI) or the content of an http(s) URL to `out`."""
    too_large = ValueError(f"audio too large (at most {max_bytes >> 20} MB)")
    src = src.strip()
    if own := own_file(src):
        if own.stat().st_size > max_bytes:
            raise too_large
        with own.open("rb") as f:
            await asyncio.to_thread(shutil.copyfileobj, f, out)
        return
    if src.startswith(("http://", "https://")):
        try:
            async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client, client.stream("GET", src) as r:
                r.raise_for_status()
                size = 0
                async for part in r.aiter_bytes():
                    size += len(part)
                    if size > max_bytes:
                        raise too_large
                    out.write(part)
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise ValueError(f"could not download the audio: {e or type(e).__name__}") from e
        return
    if src.startswith("data:"):
        src = src.split(",", 1)[1]
    data = base64.b64decode(src, validate=False)
    if len(data) > max_bytes:
        raise too_large
    out.write(data)


async def load_audio_source(src: str, max_bytes: int = 30 * 1024 * 1024) -> bytes:
    """Accept base64 (optionally a data: URI) or an http(s) URL."""
    buf = io.BytesIO()
    await fetch_audio_source(src, buf, max_bytes)
    return buf.getvalue()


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
