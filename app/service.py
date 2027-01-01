"""Engine routing, voice cloning resolution, batching and encoding."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from . import links, subtitles
from .audio import decode_audio, encode_audio, join_video, load_audio_source, media_type, own_file, to_asr_wav
from .config import settings
from .engines.base import Engine, SynthRequest, SynthResult, VoiceInfo
from .history import history
from .schemas import SoundRequest, SpeechRequest
from .voices import VoiceStore

log = logging.getLogger("chorus-tts.service")

MODEL_ALIASES = {
    "qwen3": "qwen3", "qwen3-tts": "qwen3", "qwen": "qwen3", "qwen-tts": "qwen3",
    "kokoro": "kokoro", "kokoro-82m": "kokoro",
    "edge": "edge", "edge-tts": "edge",
    "chatterbox": "chatterbox", "chatterbox-tts": "chatterbox",
    "indextts2": "indextts2", "indextts-2": "indextts2", "index-tts": "indextts2", "indextts": "indextts2",
    "cosyvoice3": "cosyvoice3", "cosyvoice": "cosyvoice3", "cosyvoice-3": "cosyvoice3",
    "fun-cosyvoice3": "cosyvoice3",
    "f5": "f5", "f5-tts": "f5", "f5tts": "f5",
    "piper": "piper", "piper-tts": "piper",
    "breezyvoice": "breezyvoice", "breezy": "breezyvoice", "breeze": "breezyvoice", "breeze-tts": "breezyvoice",
    "breezyvoice-300m": "breezyvoice",
    "stable-audio-3-sfx": "stable-audio-3-sfx", "stable-audio-3-small-sfx": "stable-audio-3-sfx",
    "stable-audio-3": "stable-audio-3-sfx",
    "stable-audio-open": "stable-audio-open", "stable-audio-open-1.0": "stable-audio-open",
    "qwen3-asr": "qwen3-asr", "qwen3-asr-1.7b": "qwen3-asr", "qwen3-asr-0.6b": "qwen3-asr-0.6b",
    "whisper-turbo": "whisper-turbo", "whisper": "whisper-turbo", "whisper-large-v3-turbo": "whisper-turbo",
    "whisper-large-v3": "whisper-large-v3", "whisper-large": "whisper-large-v3", "whisper-small": "whisper-small",
    "parakeet": "parakeet", "parakeet-v3": "parakeet", "parakeet-tdt-0.6b-v3": "parakeet",
    "cohere-nano": "cohere-nano", "cohere-transcribe-2.0-nano": "cohere-nano",
    "sensevoice": "sensevoice", "sensevoice-small": "sensevoice",
}
PUBLIC_MODEL_NAMES = {"qwen3": "qwen3-tts", "kokoro": "kokoro", "edge": "edge-tts", "chatterbox": "chatterbox",
                      "indextts2": "indextts2", "cosyvoice3": "cosyvoice3", "f5": "f5-tts", "piper": "piper",
                      "breezyvoice": "breezyvoice", "stable-audio-3-sfx": "stable-audio-3-sfx",
                      "stable-audio-open": "stable-audio-open",
                      **{n: n for n in ("qwen3-asr", "qwen3-asr-0.6b", "whisper-turbo", "whisper-large-v3",
                                        "whisper-small", "parakeet", "cohere-nano", "sensevoice")}}
DEFAULT_SOUND_ENGINE = "stable-audio-3-sfx"
DEFAULT_ASR_ENGINE = "qwen3-asr"
OPENAI_MODELS = {"tts-1", "tts-1-hd", "gpt-4o-mini-tts", "", "default"}
# whisper-1 means "the default speech-to-text engine", as tts-1 does for speech. Real Whisper: whisper-turbo etc.
OPENAI_ASR_MODELS = {"whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "", "default"}
KIND_USE = {"speech": "generates speech; use /v1/audio/speech",
            "sound": "generates sound effects; use /v1/audio/sound-effects",
            "asr": "turns speech into text; use /v1/audio/transcriptions"}
KOKORO_VOICE_RE = re.compile(r"^[abefhijpz][fm]_[a-z]+$")
PIPER_VOICE_RE = re.compile(r"^[a-z]{2,3}_[A-Z]{2}-[A-Za-z0-9_]+-(x_low|low|medium|high)$")


TRANSCRIPT_FORMATS = ("json", "text", "srt", "vtt", "verbose_json")
TIMED_FORMATS = TRANSCRIPT_FORMATS[2:]


class UserError(ValueError):
    """Bad request (HTTP 400)."""


class FileTooLarge(UserError):
    """HTTP 413."""


def check_asr_size(size: int) -> None:
    if size > settings.asr_max_upload_mb << 20:
        raise FileTooLarge(f"the file is too large: at most {settings.asr_max_upload_mb} MB are supported "
                           "(ASR_MAX_UPLOAD_MB)")


@dataclass
class SpeechOutput:
    data: bytes
    media_type: str
    fmt: str
    engine: str
    duration: float
    seed: int | None = None             # sound effects only
    entry: int | None = None            # its id in the history


@dataclass
class TranscriptOutput:
    text: str
    language: str | None
    duration: float
    engine: str
    segments: list[dict] | None = None      # with timestamps: id, start, end, text
    words: list[dict] | None = None         # with timestamps: word, start, end

    def subtitles(self, fmt: str) -> str:
        """fmt: srt or vtt."""
        return subtitles.render(self.segments or [], fmt)


def check_transcript_format(fmt: str) -> None:
    if fmt not in TRANSCRIPT_FORMATS:
        raise UserError(f"unsupported response_format '{fmt}'. Use one of {', '.join(TRANSCRIPT_FORMATS)}")


class TTSService:
    def __init__(self) -> None:
        self.engines: dict[str, Engine] = {}
        self.voices = VoiceStore(settings.voices_dir)
        settings.outputs_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- lifecycle
    async def startup(self) -> None:
        from .manager import apply_hf_token

        apply_hf_token()
        from .engines import worker as wk
        for i, name in enumerate(wk.SPECS):
            if name not in settings.engines:
                continue
            # Registered even when not installed yet: it can be installed from /ui at runtime.
            self.engines[name] = wk.WorkerProcessEngine(name, settings.worker_base_port + i)
            if not wk.installed(name):
                log.info("engine %s is not installed (install it from /ui)", name)
        if "edge" in settings.engines:
            from .engines.edge import EdgeEngine
            self.engines["edge"] = EdgeEngine()
        if not self.engines:
            raise RuntimeError("No engines enabled; set ENGINES")
        for name, eng in self.engines.items():
            if name not in settings.preload_engines:
                continue
            if reason := self.unavailable(name):
                log.warning("not preloading: %s", reason)
                continue
            t0 = time.time()
            await eng.load()
            log.info("engine %s ready in %.1fs", name, time.time() - t0)

    async def shutdown(self) -> None:
        from .engines.worker import manager
        await manager.shutdown()

    # ------------------------------------------------------------- routing
    def _engine(self, name: str) -> Engine:
        if reason := self.unavailable(name):
            raise UserError(reason)
        return self.engines[name]

    def unavailable(self, name: str) -> str | None:
        """Why an engine cannot be used right now, or None when it is ready to take requests."""
        from .manager import consent_given, manager

        if name not in self.engines:
            return f"engine '{name}' is not enabled (enabled: {self.available()})"
        if name in manager.disabled:
            return f"engine '{name}' is disabled. Enable it in /ui or POST /admin/engines/{name}/enabled"
        if getattr(self.engines[name], "installed", True) is False:
            return f"engine '{name}' is not installed. Install it from /ui or POST /admin/engines/{name}/setup"
        if not consent_given(name):
            return (f"engine '{name}' requires accepting its license first: open /ui, or "
                    f"POST /admin/engines/{name}/consent, or set ACCEPT_LICENSES={name}")
        return None

    def available(self, kind: str | None = None) -> list[str]:
        """Engines exposed through the REST API and MCP; kind: speech, sound, asr or None for all."""
        return [n for n, e in self.engines.items() if kind in (None, e.kind) and self.unavailable(n) is None]

    def default_engine(self) -> str:
        """DEFAULT_ENGINE, or while that one is not usable, Qwen3 or Kokoro: the local engines that know
        the OpenAI voice names. Never Edge by itself, because Edge sends the text to Microsoft."""
        want = settings.default_engine
        return next((n for n in (want, "qwen3", "kokoro") if n in self.engines and self.engines[n].kind == "speech"
                     and self.unavailable(n) is None), want)

    def _default_of(self, kind: str, preferred: str) -> str:
        """The preferred engine of a kind, or another usable one while that is not available."""
        usable = self.available(kind)
        return preferred if preferred in usable or not usable else usable[0]

    def _check_kind(self, name: str, kind: str, model: str) -> None:
        if name in self.engines and self.engines[name].kind != kind:
            raise UserError(f"'{model}' {KIND_USE[self.engines[name].kind]}")

    def _unknown_model(self, model: str, kind: str, also: str = "") -> UserError:
        key = model.strip().lower()
        for names, other in ((OPENAI_MODELS, "speech"), (OPENAI_ASR_MODELS, "asr")):
            if key in names and other != kind:
                return UserError(f"'{model}' {KIND_USE[other]}")
        return UserError(f"unknown model '{model}'. Use {also}one of "
                         f"{[PUBLIC_MODEL_NAMES[n] for n in self.available(kind)]}")

    def route(self, req: SpeechRequest) -> str:
        model = (req.model or "").strip().lower()
        if model in MODEL_ALIASES:
            name = MODEL_ALIASES[model]
            self._check_kind(name, "speech", req.model)
            return name
        if model not in OPENAI_MODELS:
            raise self._unknown_model(req.model, "speech", "tts-1 or ")
        # OpenAI generic model name: infer engine from the request.
        voice = (req.voice or "").strip()
        if req.reference_audio or req.voice_design or self._stored_voice_name(voice):
            return "qwen3"
        if voice.endswith("Neural") and "edge" in self.engines:
            return "edge"
        if KOKORO_VOICE_RE.match(voice) and "kokoro" in self.engines:
            return "kokoro"
        if PIPER_VOICE_RE.match(voice) and "piper" in self.engines:
            return "piper"
        name = self.default_engine()
        self._check_kind(name, "speech", name)
        return name

    def _stored_voice_name(self, voice: str | None) -> str | None:
        if not voice:
            return None
        name = voice[6:] if voice.startswith("clone:") else voice
        return name if self.voices.exists(name) else None

    async def build(self, req: SpeechRequest) -> tuple[str, SynthRequest]:
        text = (req.input or "").strip()
        if not text:
            raise UserError("input is empty")
        if len(text) > settings.max_input_chars:
            raise UserError(f"input longer than {settings.max_input_chars} characters")
        engine = self.route(req)
        self._engine(engine)
        sreq = SynthRequest(text=text, voice=req.voice, language=req.language,
                            instructions=req.instructions, speed=req.speed,
                            voice_design=req.voice_design, options=req.options)
        stored = self._stored_voice_name(req.voice)
        if req.reference_audio:
            try:
                raw = await load_audio_source(req.reference_audio)
                wav, sr = await asyncio.get_running_loop().run_in_executor(None, decode_audio, raw, 24000)
            except Exception as e:  # noqa: BLE001
                raise UserError(f"could not read reference_audio: {e}") from e
            digest = hashlib.sha256(wav.tobytes() + (req.reference_text or "").encode()).hexdigest()[:24]
            sreq.ref_audio, sreq.ref_text, sreq.clone_key = (wav, sr), req.reference_text, f"adhoc:{digest}"
            sreq.voice = None
        elif stored:
            meta, ref = self.voices.get(stored)
            sreq.ref_audio, sreq.ref_text = ref, meta.get("ref_text")
            sreq.clone_key = f"voice:{stored}:{meta.get('sha')}"
            sreq.voice = None
            if not sreq.language and meta.get("language"):
                sreq.language = meta["language"]
        return engine, sreq

    # ------------------------------------------------------------- synthesis
    async def _encode(self, result: SynthResult, fmt: str, engine: str, seed: int | None = None) -> SpeechOutput:
        data = await asyncio.get_running_loop().run_in_executor(
            None, encode_audio, result.audio, result.sample_rate, fmt)
        return SpeechOutput(data=data, media_type=media_type(fmt), fmt=fmt, engine=engine,
                            duration=round(len(result.audio) / result.sample_rate, 3), seed=seed)

    async def _recorded(self, kind: str, model: str | None, text: str, work, link: str | None = None):
        """Await `work` and put it in the history, also when it fails."""
        try:
            return await work
        except (Exception, asyncio.CancelledError) as e:
            history.add(kind, model, text, link=link, error=str(e) or "cancelled")
            raise

    async def speak(self, req: SpeechRequest) -> SpeechOutput:
        out = await self._recorded("speech", req.model, req.input or "", self._speak(req))
        out.entry = history.add("speech", out.engine, req.input, seconds=out.duration)
        return out

    async def _speak(self, req: SpeechRequest) -> SpeechOutput:
        engine, sreq = await self.build(req)
        try:
            result = await self.engines[engine].synthesize(sreq)
        except (ValueError, KeyError) as e:
            raise UserError(str(e)) from e
        return await self._encode(result, req.response_format, engine)

    async def speak_batch(self, reqs: list[SpeechRequest]) -> list[SpeechOutput | Exception]:
        return self._record_batch("speech", reqs, [r.input for r in reqs], await self._batch(reqs, self.build))

    @staticmethod
    def _record_batch(kind: str, reqs: list, texts: list[str], outs: list) -> list:
        for req, text, out in zip(reqs, texts, outs):
            if isinstance(out, Exception):
                history.add(kind, req.model, text or "", error=str(out))
            else:
                out.entry = history.add(kind, out.engine, text, seconds=out.duration)
        return outs

    def build_sound(self, req: SoundRequest) -> tuple[str, SynthRequest]:
        prompt = req.prompt.strip()
        if not prompt:
            raise UserError("prompt is empty")
        if len(prompt) > settings.max_input_chars:
            raise UserError(f"prompt longer than {settings.max_input_chars} characters")
        if req.model:
            name = MODEL_ALIASES.get(req.model.strip().lower())
            if name is None:
                raise self._unknown_model(req.model, "sound")
            self._check_kind(name, "sound", req.model)
        else:
            name = self._default_of("sound", DEFAULT_SOUND_ENGINE)
        limit = self._engine(name).spec.max_seconds  # type: ignore[attr-defined]
        if req.duration > limit:
            raise UserError(f"{PUBLIC_MODEL_NAMES[name]} generates at most {limit:g} seconds (asked for "
                            f"{req.duration:g})")
        seed = random.randrange(2**32) if req.seed is None else req.seed
        return name, SynthRequest(text=prompt, options={
            **(req.options or {}), "duration": req.duration, "seed": seed, "negative_prompt": req.negative_prompt})

    async def sound(self, req: SoundRequest) -> SpeechOutput:
        out = (await self.sound_batch([req]))[0]
        if isinstance(out, (ValueError, KeyError)):
            raise UserError(str(out)) from out
        if isinstance(out, Exception):
            raise out
        return out

    async def sound_batch(self, reqs: list[SoundRequest]) -> list[SpeechOutput | Exception]:
        async def build(req: SoundRequest) -> tuple[str, SynthRequest]:
            return self.build_sound(req)

        return self._record_batch("sound", reqs, [r.prompt for r in reqs], await self._batch(reqs, build))

    # ------------------------------------------------------------- speech to text
    def route_asr(self, model: str | None) -> str:
        key = (model or "").strip().lower()
        if key in OPENAI_ASR_MODELS:
            return self._default_of("asr", DEFAULT_ASR_ENGINE)
        if key not in MODEL_ALIASES:
            raise self._unknown_model(key, "asr", "whisper-1 or ")
        self._check_kind(MODEL_ALIASES[key], "asr", model)  # type: ignore[arg-type]
        return MODEL_ALIASES[key]

    async def transcribe(self, audio: BinaryIO | None, model: str | None = None, language: str | None = None,
                         url: str | None = None, timestamps: bool = False) -> TranscriptOutput:
        out = await self._recorded("transcript", model, "", self._transcribe(audio, model, language, url, timestamps), url)
        history.add("transcript", out.engine, out.text, seconds=out.duration, link=url)
        return out

    async def _transcribe(self, audio: BinaryIO | None, model: str | None = None, language: str | None = None,
                          url: str | None = None, timestamps: bool = False) -> TranscriptOutput:
        """audio: an open audio or video file, in any format ffmpeg reads. Or url: a link for yt-dlp, or the
        link of a file that this server made.
        timestamps: also return subtitle segments and words with their times."""
        if (audio is None) == (not url):
            raise UserError("send either audio or a url")
        name = self.route_asr(model)
        engine = self._engine(name)
        if audio is not None:
            check_asr_size(audio.seek(0, 2))
            audio.seek(0)
        with tempfile.TemporaryDirectory(prefix="asr-") as tmp:
            src, wav = Path(tmp) / "upload", Path(tmp) / "audio.wav"

            def save() -> None:
                with src.open("wb") as f:
                    shutil.copyfileobj(audio, f)

            try:
                own = own_file(url) if url else None
                if own:
                    src = own
                elif url:
                    self._check_links()
                    (src, *_), _ = await links.download(url, Path(tmp))
                else:
                    await asyncio.to_thread(save)
                seconds = await to_asr_wav(src, wav, engine.spec.max_seconds)  # type: ignore[attr-defined]
                if not own:
                    src.unlink()    # can be gigabytes
                out = await engine.transcribe(wav, language, timestamps)  # type: ignore[attr-defined]
            except ValueError as e:
                raise UserError(str(e)) from e
        res = TranscriptOutput(text=out.text, language=out.language, duration=round(seconds, 3), engine=name)
        if timestamps:
            words = subtitles.merge_words(out.words or [])
            res.segments = subtitles.segments(words)
            res.words = [{"word": w.text.strip(), "start": round(w.start, 3), "end": round(w.end, 3)} for w in words]
        return res

    def links_unavailable(self) -> str | None:
        """Why links cannot be used, or None."""
        from .manager import manager

        if not links.status()["installed"]:
            return "links need the yt-dlp add-on. Install it from /ui or POST /admin/yt-dlp"
        if "yt-dlp" in manager.disabled:
            return "links are disabled. Enable yt-dlp in /ui or POST /admin/yt-dlp/enabled"
        return None

    def _check_links(self) -> None:
        if reason := self.links_unavailable():
            raise UserError(reason)

    async def download_video(self, url: str) -> dict:
        """Save the video behind a link for yt-dlp among the generated files, which are deleted after a while."""
        out = await self._recorded("video", "yt-dlp", "", self._download_video(url), url)
        history.add("video", "yt-dlp", out["title"] or "", seconds=out["duration"], link=url, file=out["url"].rsplit("/", 1)[-1])
        return out

    async def _download_video(self, url: str) -> dict:
        self._check_links()
        with tempfile.TemporaryDirectory(prefix="video-") as tmp:
            try:
                files, info = await links.download(url, Path(tmp), video=True)
                out = await join_video(files, Path(tmp))
            except ValueError as e:
                raise UserError(str(e)) from e
            fid = f"{uuid.uuid4().hex}{out.suffix}"
            size = out.stat().st_size
            await asyncio.to_thread(shutil.move, out, settings.outputs_dir / fid)
        return {"url": self.file_url(fid), "title": info.get("title"), "duration": info.get("duration"), "bytes": size}

    # ------------------------------------------------------------- batches
    async def _batch(self, reqs: list, build) -> list[SpeechOutput | Exception]:
        """Run many requests: one job per engine, so each model loads once. Results keep the order of
        `reqs`; a failed item becomes an exception in its place and does not affect the others."""
        if len(reqs) > settings.max_batch_items:
            raise UserError(f"batch too large (max {settings.max_batch_items} items)")
        results: list[SpeechOutput | Exception] = [RuntimeError("not processed")] * len(reqs)
        groups: dict[str, list[tuple[int, SynthRequest]]] = {}
        for i, r in enumerate(reqs):
            try:
                engine, sreq = await build(r)
                groups.setdefault(engine, []).append((i, sreq))
            except Exception as e:  # noqa: BLE001
                results[i] = e

        async def run_group(engine: str, items: list[tuple[int, SynthRequest]]) -> None:
            outs = await self.engines[engine].synthesize_many([sreq for _, sreq in items])
            for (i, sreq), o in zip(items, outs):
                try:
                    if isinstance(o, Exception):
                        raise o
                    results[i] = await self._encode(o, reqs[i].response_format, engine, (sreq.options or {}).get("seed"))
                except Exception as e:  # noqa: BLE001
                    results[i] = e

        await asyncio.gather(*(run_group(e, items) for e, items in groups.items()))
        return results

    # ------------------------------------------------------------- models
    async def describe_model(self, engine: str) -> dict:
        eng = self._engine(engine)
        try:
            langs = await eng.get_languages()
        except Exception as e:  # noqa: BLE001
            log.warning("languages for %s unavailable: %s", engine, e)
            langs = list(eng.languages)
        return {
            "id": PUBLIC_MODEL_NAMES[engine], "object": "model", "owned_by": "chorus-tts", "engine": engine,
            "type": eng.kind, "description": eng.description, "license": eng.license,
            "languages": langs, "voice_clone": eng.supports_clone,
            "instructions": eng.supports_instructions, "gpu": eng.uses_gpu,
            "loaded": getattr(eng, "running", True),
            "installed": getattr(eng, "installed", True), "default_voice": eng.default_voice(),
            "default": engine == self.default_engine(),
            **({"max_seconds": eng.spec.max_seconds} if eng.kind != "speech" else {}),  # type: ignore[attr-defined]
        }

    async def list_models(self) -> list[dict]:
        out = [{"id": m, "object": "model", "owned_by": "chorus-tts", "alias_for": PUBLIC_MODEL_NAMES[
            self.default_engine()], "description": "OpenAI-compatible alias for DEFAULT_ENGINE "
            "(the voice can also select the engine)"} for m in ("tts-1", "tts-1-hd", "gpt-4o-mini-tts")]
        out += list(await asyncio.gather(*(self.describe_model(e) for e in self.available())))
        return out

    def resolve_model_id(self, model_id: str) -> str:
        key = model_id.strip().lower()
        if key in OPENAI_MODELS:
            return self.default_engine()
        if key in MODEL_ALIASES:
            return MODEL_ALIASES[key]
        raise UserError(f"unknown model '{model_id}'")

    # ------------------------------------------------------------- voices
    async def list_voices(self, engine: str | None = None, language: str | None = None) -> list[dict]:
        out = await self._list_voices(engine)
        if language:
            want = language.lower().replace("_", "-")
            out = [v for v in out if (v.get("language") or "").lower().replace("_", "-").startswith(want)]
        return out

    async def _list_voices(self, engine: str | None = None) -> list[dict]:
        out: list[dict] = []
        for meta in self.voices.list():
            if engine in (None, "qwen3", "clone"):
                out.append(VoiceInfo(id=meta["name"], engine="qwen3", name=meta["name"],
                                     language=meta.get("language"), description=meta.get("description"),
                                     cloned=True).as_dict())
        for name in self.available("speech"):
            if engine in (None, name):
                out.extend(v.as_dict() for v in await self.engines[name].list_voices())
        return out

    async def create_voice(self, name: str, audio: bytes, ref_text: str | None, language: str | None,
                           description: str | None, overwrite: bool) -> dict:
        if "qwen3" not in self.engines:
            raise UserError("voice cloning requires the qwen3 engine")
        try:
            meta = await asyncio.get_running_loop().run_in_executor(
                None, lambda: self.voices.create(name, audio, ref_text, language, description, overwrite))
        except FileExistsError as e:
            raise UserError(str(e)) from e
        except ValueError as e:
            raise UserError(str(e)) from e
        if not meta["ref_text"] and self.available("asr"):
            # Cloning is better with the transcript. Without one the voice works too, so problems are not errors.
            try:
                with self.voices.clip(name).open("rb") as f:        # the clip as kept: it may have been cut
                    heard = (await self._transcribe(f, language=language)).text
                if heard:
                    meta = self.voices.set_auto_text(name, meta, heard)
            except Exception as e:  # noqa: BLE001
                log.warning("no automatic transcript for the voice %s: %s", name, e)
        return meta

    def delete_voice(self, name: str) -> bool:
        return self.voices.delete(name)

    # ------------------------------------------------------------- files
    def save_output(self, out: SpeechOutput) -> str:
        fid = f"{uuid.uuid4().hex}.{out.fmt}"
        (settings.outputs_dir / fid).write_bytes(out.data)
        history.set_file(out.entry, fid)
        return fid

    def output_summary(self) -> dict[str, dict[str, int]]:
        """How many generated files there are, and their size in bytes."""
        res = {kind: {"files": 0, "bytes": 0} for kind in ("audio", "video")}
        for p in settings.outputs_dir.iterdir():
            try:
                size = p.stat().st_size
            except FileNotFoundError:       # deleted meanwhile
                continue
            group = res["video" if p.suffix in (".mp4", ".mkv") else "audio"]
            group["files"] += 1
            group["bytes"] += size
        return res

    def clear_outputs(self) -> tuple[int, int]:
        """Delete all generated files; returns how many, and their size in bytes."""
        files = [p for p in settings.outputs_dir.iterdir() if p.is_file()]
        size = sum(p.stat().st_size for p in files)
        for p in files:
            p.unlink(missing_ok=True)
        return len(files), size

    def file_url(self, fid: str) -> str:
        return f"{settings.public_base_url}/files/{fid}" if settings.public_base_url else f"/files/{fid}"

    async def cleanup_loop(self) -> None:
        while True:
            try:
                cutoff = time.time() - settings.output_ttl_seconds
                history.clear(before=cutoff)
                for d in (settings.outputs_dir, settings.data_dir / "tmp" / "refs"):  # refs: clips sent to workers
                    for p in d.iterdir() if d.is_dir() else ():
                        if p.is_file() and p.stat().st_mtime < cutoff:
                            p.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                log.exception("cleanup failed")
            await asyncio.sleep(600)

    def health(self) -> dict:
        return {"status": "ok", "engines": self.available(), "default_engine": self.default_engine()}


service = TTSService()
