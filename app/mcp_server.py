"""MCP server (Streamable HTTP transport only, mounted at /mcp)."""
from __future__ import annotations

import base64
import json
import logging
import tempfile
import time
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import AudioContent, TextContent
from starlette.requests import ClientDisconnect

from .audio import fetch_audio_source, load_audio_source
from .config import settings
from .disconnect import until_disconnect
from .engines.worker import BusyError
from .history import source
from .schemas import SoundRequest, SpeechRequest
from .service import PUBLIC_MODEL_NAMES, TIMED_FORMATS, TTSService, check_transcript_format, service

log = logging.getLogger("chorus-tts.mcp")

INSTRUCTIONS = """Local text-to-speech, speech-to-text and sound-effects server with several engines (selected by `model`).
Use list_models to see which engines are available and what each one supports (languages, voice cloning,
style instructions), and list_voices to discover voices.
Engines share one GPU and take turns, so a call may wait for others; the first call to an engine loads it
and may take a while. To generate several clips, one batch call is faster than many single calls.
Clone a voice once with register_voice, then use its name as `voice`.
Use transcribe to turn a recording into text or subtitles.
Generated audio is returned inline (base64) and as a download URL."""

# What to tell clients about each engine's `options`; engines that are not listed take none worth naming.
OPTION_HINTS = {
    "chatterbox": 'chatterbox {"exaggeration": 0.7, "cfg_weight": 0.3}',
    "indextts2": 'indextts2 {"emo_vector": [0,0,0.8,0,0,0,0,0]}',
    "f5": 'f5-tts {"nfe_step": 32}',
    "piper": 'piper {"speaker_id": 3}',
}


class ChorusMCP(MCPServer):
    """Fills the engine names into tool descriptions on every tools/list, so clients are only told
    about engines that are enabled and installed. Placeholders: <MODELS>, <CLONE_MODELS>, <ENGINES>,
    <OPTIONS>, <SOUND_MODELS>, <ASR_MODELS>, <SERVER>. Sound and speech-to-text tools are listed only when such a
    model is available, and download_video only while links can be used."""

    KIND_TOOLS = {"generate_sound_effect": "sound", "batch_generate_sound_effects": "sound", "transcribe": "asr"}

    async def list_tools(self):
        names = service.available("speech")
        limited = {kind: [f"{PUBLIC_MODEL_NAMES[n]} (up to {service.engines[n].spec.max_seconds:g} s)"
                          for n in service.available(kind)] for kind in ("sound", "asr")}
        clone = [PUBLIC_MODEL_NAMES[n] for n in names if service.engines[n].supports_clone]
        fill = {
            "<MODELS>": ", ".join(["tts-1 (default engine, auto-routed by voice)",
                                   *(PUBLIC_MODEL_NAMES[n] for n in names)]),
            "<CLONE_MODELS>": ", ".join(clone) or "none available",
            "<ENGINES>": ", ".join(names),
            "<SOUND_MODELS>": ", ".join(limited["sound"]),
            "<ASR_MODELS>": ", ".join(limited["asr"]),
            "<SERVER>": settings.public_base_url or "http://ADDRESS-OF-THIS-SERVER",
            "<OPTIONS>": "; ".join(OPTION_HINTS[n] for n in names if n in OPTION_HINTS) or "none for these engines",
        }
        tools = []
        for tool in await super().list_tools():
            if tool.name in self.KIND_TOOLS and not limited[self.KIND_TOOLS[tool.name]]:
                continue
            if tool.name == "download_video" and service.links_unavailable():
                continue
            text = tool.description or ""
            for key, value in fill.items():
                text = text.replace(key, value)
            tools.append(tool.model_copy(update={"description": text}))
        return tools

    async def call_tool(self, name, arguments, context=None):
        """Log every tool call; the access log only shows `POST /mcp`. Texts are the caller's data, so
        only their length is logged. The library logs the reason of a failure."""
        details = [f"{k}={arguments[k]!r:.80}" for k in ("model", "voice", "engine") if arguments.get(k)]
        details += [f"{k}={len(arguments[k])} chars" for k in ("text", "prompt") if isinstance(arguments.get(k), str)]
        if isinstance(arguments.get("items"), list):
            details.append(f"items={len(arguments['items'])}")
        call = " ".join([f"{name!r:.80}", *details])
        log.info("tool %s started", call)
        source.set("mcp")
        t0, outcome = time.monotonic(), "failed"
        try:
            result = await super().call_tool(name, arguments, context)
            outcome = "done"
            return result
        except UnexpectedToolError as e:
            # The library hides the reason of anything but a ToolError. These are meant for the caller.
            if isinstance(e.__cause__, (ValueError, BusyError)):  # UserError is a ValueError
                raise ToolError(f"{e}: {e.__cause__}") from e.__cause__
            raise
        finally:
            log.info("tool %s %s in %.1fs", call, outcome, time.monotonic() - t0)


mcp = ChorusMCP("chorus-tts", instructions=INSTRUCTIONS, version="1.0.0")


def build_http_app():
    """Streamable HTTP app (the only transport exposed), served at /mcp."""
    return mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        host="0.0.0.0",
        # The server is meant to be reached by hostname/IP from other machines;
        # protect it with API_KEY instead of a Host allow-list.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        max_request_body_size=64 * 1024 * 1024,  # reference audio can be sent as base64
    )


async def _result(svc: TTSService, req: SpeechRequest | SoundRequest, include_audio: bool) -> list[Any]:
    out = await (svc.sound(req) if isinstance(req, SoundRequest) else svc.speak(req))
    fid = svc.save_output(out)
    info = {"engine": out.engine, "format": out.fmt, "duration_seconds": out.duration,
            "bytes": len(out.data), "url": svc.file_url(fid)}
    if out.seed is not None:
        info["seed"] = out.seed
    blocks: list[Any] = [TextContent(type="text", text=json.dumps(info))]
    if include_audio:
        blocks.append(AudioContent(type="audio", data=base64.b64encode(out.data).decode(), mimeType=out.media_type))
    return blocks


@mcp.tool()
async def text_to_speech(
    text: str,
    voice: str | None = None,
    model: str = "tts-1",
    language: str | None = None,
    instructions: str | None = None,
    speed: float = 1.0,
    format: str = "mp3",
    include_audio: bool = True,
    options: dict | None = None,
) -> list[Any]:
    """Convert text to speech.

    Args:
        text: Text to speak.
        voice: Preset voice from list_voices, an OpenAI voice name (alloy, echo, nova, ...), or the name of
            a registered cloned voice.
        model: One of: <MODELS>.
        language: Optional language hint, e.g. en, zh, ja, Auto.
        instructions: Optional speaking-style prompt, e.g. "cheerful, fast" (models with `instructions` in
            list_models).
        speed: 0.25 - 4.0.
        format: mp3, opus, aac, flac, wav or pcm.
        include_audio: Return the audio inline as base64 in addition to the download URL.
        options: Engine-specific knobs: <OPTIONS>.
    """
    req = SpeechRequest(model=model, input=text, voice=voice, language=language, instructions=instructions,
                        speed=speed, response_format=format, options=options)  # type: ignore[arg-type]
    return await _result(service, req, include_audio)


@mcp.tool()
async def clone_voice_speech(
    text: str,
    reference_audio: str,
    reference_text: str | None = None,
    language: str | None = None,
    speed: float = 1.0,
    format: str = "mp3",
    include_audio: bool = True,
    model: str = "qwen3-tts",
    instructions: str | None = None,
    options: dict | None = None,
) -> list[Any]:
    """Speak `text` in the voice of a reference recording (zero-shot voice clone).

    Args:
        text: Text to speak.
        reference_audio: Reference clip (3-10 s, clean speech) as base64, data URI, or http(s) URL.
        reference_text: Exact transcript of the reference clip (strongly recommended for quality).
        language: Optional language of `text`.
        speed: 0.25 - 4.0.
        format: mp3, opus, aac, flac, wav or pcm.
        include_audio: Return the audio inline as base64 in addition to the download URL.
        model: Cloning engine, one of: <CLONE_MODELS>. The default is qwen3-tts.
        instructions: Emotion/style prompt (models with `instructions` in list_models).
        options: Engine-specific knobs (see text_to_speech).
    """
    req = SpeechRequest(model=model, input=text, reference_audio=reference_audio,
                        reference_text=reference_text, language=language, speed=speed, instructions=instructions,
                        options=options, response_format=format)  # type: ignore[arg-type]
    return await _result(service, req, include_audio)


@mcp.tool()
async def design_voice_speech(
    text: str,
    voice_description: str,
    language: str | None = None,
    format: str = "mp3",
    include_audio: bool = True,
) -> list[Any]:
    """Create a brand-new voice from a description and speak `text` (needs QWEN_ENABLE_DESIGN=true).

    Args:
        text: Text to speak.
        voice_description: e.g. "a warm middle-aged female narrator with a slight British accent".
    """
    req = SpeechRequest(model="qwen3-tts", input=text, instructions=voice_description, voice_design=True,
                        language=language, response_format=format)  # type: ignore[arg-type]
    return await _result(service, req, include_audio)


@mcp.tool()
async def batch_text_to_speech(items: list[dict], format: str = "mp3", include_audio: bool = False) -> list[Any]:
    """Synthesize many texts in one call (GPU-batched). Returns a download URL per item.

    Items may use different models: each model is loaded once, and results come back in the order of
    the items. One failed item does not affect the others.

    Args:
        items: List of objects with keys: text (required), and optionally id, voice, model, language,
            instructions, speed, reference_audio, reference_text, options.
        format: Audio format for all items.
        include_audio: Also return every clip inline as base64 (can be large).
    """
    reqs = []
    for it in items:
        reqs.append(SpeechRequest(
            model=it.get("model", "tts-1"), input=it.get("text") or it.get("input") or "",
            voice=it.get("voice"), language=it.get("language"), instructions=it.get("instructions"),
            speed=float(it.get("speed", 1.0)), reference_audio=it.get("reference_audio"),
            reference_text=it.get("reference_text"), options=it.get("options"), response_format=format))  # type: ignore[arg-type]
    return _batch_result(items, await service.speak_batch(reqs), include_audio)


def _batch_result(items: list[dict], outs: list, include_audio: bool) -> list[Any]:
    summary, audio_blocks = [], []
    for i, (it, out) in enumerate(zip(items, outs)):
        rid = str(it.get("id", i))
        if isinstance(out, Exception):
            summary.append({"id": rid, "ok": False, "error": str(out)})
            continue
        fid = service.save_output(out)
        summary.append({"id": rid, "ok": True, "engine": out.engine, "duration_seconds": out.duration,
                        "url": service.file_url(fid), **({} if out.seed is None else {"seed": out.seed})})
        if include_audio:
            audio_blocks.append(AudioContent(type="audio", data=base64.b64encode(out.data).decode(),
                                             mimeType=out.media_type))
    return [TextContent(type="text", text=json.dumps(summary)), *audio_blocks]


@mcp.tool()
async def generate_sound_effect(
    prompt: str,
    duration: float = 5.0,
    model: str | None = None,
    seed: int | None = None,
    negative_prompt: str | None = None,
    format: str = "mp3",
    include_audio: bool = True,
    options: dict | None = None,
) -> list[Any]:
    """Generate a sound effect or ambience (not speech) from a text description, in stereo.

    Args:
        prompt: The sound, in English, e.g. "heavy rain on a tin roof with distant thunder".
        duration: Length in seconds, at least 1.
        model: One of: <SOUND_MODELS>. Leave it out for the default.
        seed: Repeat a sound you got before; the result contains the seed that was used.
        negative_prompt: What to avoid, e.g. "music, voices".
        format: mp3, opus, aac, flac or wav.
        include_audio: Return the audio inline as base64 in addition to the download URL.
        options: {"steps": more is slower and can sound better, "cfg_scale": how closely to follow the prompt}.
    """
    req = SoundRequest(prompt=prompt, model=model, duration=duration, seed=seed, negative_prompt=negative_prompt,
                       response_format=format, options=options)  # type: ignore[arg-type]
    return await _result(service, req, include_audio)


@mcp.tool()
async def batch_generate_sound_effects(items: list[dict], format: str = "mp3",
                                       include_audio: bool = False) -> list[Any]:
    """Generate many sound effects in one call. Returns a download URL per item, in the order of the items.

    Args:
        items: List of objects with keys: prompt (required), and optionally id, duration, model, seed,
            negative_prompt, options (see generate_sound_effect).
        format: Audio format for all items.
        include_audio: Also return every clip inline as base64 (can be large).
    """
    keys = ("prompt", "duration", "model", "seed", "negative_prompt", "options")
    reqs = [SoundRequest(response_format=format, **{k: it[k] for k in keys if it.get(k) is not None})  # type: ignore[arg-type]
            for it in items]
    return _batch_result(items, await service.sound_batch(reqs), include_audio)


@mcp.tool()
async def transcribe(ctx: Context, audio: str | None = None, url: str | None = None, language: str | None = None,
                     model: str | None = None, response_format: str = "json") -> str:
    """Turn the speech in an audio or video file, or behind a link, into text or subtitles. Returns the text, its
    language and the length of the recording. Long recordings take minutes.

    For a file on the user's computer, do not write it out as base64 if you can run commands. Send it with
    `curl <SERVER>/v1/audio/transcriptions -F file=@PATH -F response_format=text` (or json, srt, vtt), plus
    `-H "Authorization: Bearer KEY"` if the server has an API key.

    Args:
        audio: The link of a file that this server returned (speech, sound or video), an http(s) URL of another
            file (not of a web page), or a short file as base64 or data URI.
        url: Instead of audio: link to the page of one video or podcast episode, e.g. on YouTube. Needs the
            yt-dlp add-on on the server.
        language: The spoken language, e.g. en, zh, ja. Leave it out to detect it.
        model: One of: <ASR_MODELS>. Leave it out for the default.
        response_format: json (only the text), srt or vtt (adds the subtitle file as `subtitles`), or verbose_json
            (adds `segments` with their start and end in seconds).
    """
    check_transcript_format(response_format)
    timed = response_format in TIMED_FORMATS

    async def run():
        if audio is None:
            return await service.transcribe(None, model, language, url, timed)
        with tempfile.TemporaryFile() as f:
            await fetch_audio_source(audio, f, settings.asr_max_upload_mb << 20)
            f.seek(0)
            return await service.transcribe(f, model, language, url, timed)

    try:
        out = await until_disconnect(ctx.request_context.request, run())
    except ClientDisconnect as e:
        raise ToolError(str(e)) from e
    res = {"text": out.text, "language": out.language, "duration_seconds": out.duration, "engine": out.engine}
    if response_format == "verbose_json":
        res["segments"] = out.segments
    elif timed:
        res["subtitles"] = out.subtitles(response_format)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
async def download_video(ctx: Context, url: str) -> str:
    """Download the video at a link (up to 1080p). Returns a `url` to the file, which is kept for a day, with its
    title, duration in seconds and bytes. To get what is said in it, use transcribe instead.

    Args:
        url: Link to the page of one video, e.g. on YouTube.
    """
    try:
        return json.dumps(await until_disconnect(ctx.request_context.request, service.download_video(url)), ensure_ascii=False)
    except ClientDisconnect as e:
        raise ToolError(str(e)) from e


@mcp.tool()
async def list_models(language: str | None = None) -> str:
    """List models (`type`: speech, sound or asr) with description, license, supported languages and capabilities
    (voice_clone, instructions, loaded, default_voice).

    Args:
        language: Optional filter, e.g. "en", "zh", "zh-TW", "ja": only models supporting it.
    """
    models = await service.list_models()
    if language:
        want = language.lower().replace("_", "-")
        models = [m for m in models if any(l.lower().replace("_", "-").startswith(want) or
                                           want.startswith(l.lower().replace("_", "-"))
                                           for l in m.get("languages", []))]
    return json.dumps(models, ensure_ascii=False)


@mcp.tool()
async def list_voices(engine: str | None = None, language: str | None = None, limit: int = 200) -> str:
    """List available voices.

    Args:
        engine: Optional filter: <ENGINES>, or clone (registered cloned voices only).
        language: Optional prefix filter, e.g. "en", "zh-CN".
        limit: Max voices to return.
    """
    eng = None if engine in (None, "clone") else service.resolve_model_id(engine)
    voices = await service.list_voices(eng, language)
    if engine == "clone":
        voices = [v for v in voices if v.get("cloned")]
    return json.dumps(voices[:limit], ensure_ascii=False)


@mcp.tool()
async def register_voice(
    ctx: Context,
    name: str,
    reference_audio: str,
    reference_text: str | None = None,
    language: str | None = None,
    description: str | None = None,
    overwrite: bool = False,
) -> str:
    """Save a cloned voice so it can be reused by name as `voice` in text_to_speech.

    Args:
        name: Voice name (letters, digits, _ . -).
        reference_audio: 3-10 s clean speech as base64, data URI, or http(s) URL.
        reference_text: Exact transcript of the clip. If you leave it out and a speech-to-text model is installed,
            the server transcribes the clip; check `ref_text` in the result, and call again with overwrite to correct it.
        language: Language of the reference speaker.
        description: Free-form note.
        overwrite: Replace an existing voice with the same name.
    """
    data = await load_audio_source(reference_audio)
    try:
        meta = await until_disconnect(ctx.request_context.request, service.create_voice(
            name, data, reference_text, language, description, overwrite))
    except ClientDisconnect as e:
        raise ToolError(str(e)) from e
    return json.dumps(meta, ensure_ascii=False)


@mcp.tool()
async def delete_voice(name: str) -> str:
    """Delete a registered cloned voice."""
    return json.dumps({"deleted": service.delete_voice(name), "name": name})
