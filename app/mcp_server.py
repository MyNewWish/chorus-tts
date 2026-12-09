"""MCP server (Streamable HTTP transport only, mounted at /mcp)."""
from __future__ import annotations

import base64
import json
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import AudioContent, TextContent

from .audio import load_audio_source
from .schemas import SpeechRequest
from .service import TTSService, service

INSTRUCTIONS = """Local text-to-speech server.
Engines (model names): qwen3-tts (default; multilingual, style instructions, voice cloning),
kokoro (very fast presets), edge-tts (Microsoft online voices), chatterbox (23 languages, cloning,
emotion exaggeration), indextts2 (zh/en cloning with emotion control), cosyvoice3 (multilingual +
Chinese dialects, cloning, instructions), f5-tts (en/zh cloning), piper (lightweight CPU voices),
breezyvoice (MediaTek Breeze TTS: Taiwanese Mandarin cloning, bopomofo overrides like 好[:ㄏㄠ3]).
Extra engines start on demand; the first call to one may take a while.
Use list_voices to discover voices. Clone a voice once with register_voice, then use its name as `voice`.
Audio is returned inline (base64) and as a download URL."""


mcp = MCPServer("chorus-tts", instructions=INSTRUCTIONS, version="1.0.0")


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


async def _result(svc: TTSService, req: SpeechRequest, include_audio: bool) -> list[Any]:
    out = await svc.speak(req)
    fid = svc.save_output(out)
    info = {"engine": out.engine, "format": out.fmt, "duration_seconds": out.duration,
            "bytes": len(out.data), "url": svc.file_url(fid)}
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
        voice: Preset voice (e.g. Qwen3 'Ryan'/'Vivian', Kokoro 'af_heart', Edge 'en-US-AvaMultilingualNeural'),
            an OpenAI voice name (alloy, echo, nova, ...), or the name of a registered cloned voice.
        model: tts-1 (default engine, auto-routed by voice), qwen3-tts, kokoro, edge-tts, chatterbox,
            indextts2, cosyvoice3, f5-tts, piper or breezyvoice.
        language: Optional language hint, e.g. en, zh, ja, Auto.
        instructions: Optional speaking-style prompt for qwen3-tts, e.g. "cheerful, fast".
        speed: 0.25 - 4.0.
        format: mp3, opus, aac, flac, wav or pcm.
        include_audio: Return the audio inline as base64 in addition to the download URL.
        options: Engine-specific knobs, e.g. chatterbox {"exaggeration": 0.7, "cfg_weight": 0.3},
            indextts2 {"emo_vector": [0,0,0.8,0,0,0,0,0]}, f5 {"nfe_step": 32}.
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
        model: Cloning engine: qwen3-tts (default), chatterbox, indextts2, cosyvoice3, f5-tts or breezyvoice.
        instructions: Emotion/style prompt (indextts2, cosyvoice3).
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

    All items must use the same engine: give every item the same `model` (or leave it out for the
    default engine). A batch that mixes engines is rejected; send one batch per engine instead.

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
    outs = await service.speak_batch(reqs)
    summary, audio_blocks = [], []
    for i, (it, out) in enumerate(zip(items, outs)):
        rid = str(it.get("id", i))
        if isinstance(out, Exception):
            summary.append({"id": rid, "ok": False, "error": str(out)})
            continue
        fid = service.save_output(out)
        summary.append({"id": rid, "ok": True, "engine": out.engine, "duration_seconds": out.duration,
                        "url": service.file_url(fid)})
        if include_audio:
            audio_blocks.append(AudioContent(type="audio", data=base64.b64encode(out.data).decode(),
                                             mimeType=out.media_type))
    return [TextContent(type="text", text=json.dumps(summary)), *audio_blocks]


@mcp.tool()
async def list_models(language: str | None = None) -> str:
    """List TTS models (engines) with description, license, supported languages and capabilities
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
        engine: Optional filter: qwen3, kokoro, edge, chatterbox, indextts2, cosyvoice3, f5, piper,
            or clone (registered cloned voices only).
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
        reference_text: Exact transcript of the clip (recommended).
        language: Language of the reference speaker.
        description: Free-form note.
        overwrite: Replace an existing voice with the same name.
    """
    data = await load_audio_source(reference_audio)
    meta = await service.create_voice(name, data, reference_text, language, description, overwrite)
    return json.dumps(meta)


@mcp.tool()
async def delete_voice(name: str) -> str:
    """Delete a registered cloned voice."""
    return json.dumps({"deleted": service.delete_voice(name), "name": name})
