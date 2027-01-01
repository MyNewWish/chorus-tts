"""OpenAI-compatible REST API."""
from __future__ import annotations

import base64
import io
import json
import re
import zipfile

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from starlette.requests import ClientDisconnect

from .config import settings
from .disconnect import until_disconnect
from .engines.worker import BusyError
from .schemas import (BatchRequest, BatchResponse, BatchResultItem, SoundBatchRequest, SoundRequest, SpeechRequest)
from .service import TIMED_FORMATS, FileTooLarge, SpeechOutput, UserError, check_transcript_format, service

router = APIRouter()
TRANSCRIPTIONS = "/v1/audio/transcriptions"


def http_error(e: Exception) -> HTTPException:
    status = 500
    for kind, code in ((FileTooLarge, 413), (UserError, 400), (BusyError, 503), (ClientDisconnect, 499)):
        if isinstance(e, kind):
            status = code
            break
    return HTTPException(status_code=status, detail={"error": {"message": str(e), "type": type(e).__name__}},
                         headers={"Retry-After": "10"} if status == 503 else None)


def _audio(out: SpeechOutput) -> Response:
    headers = {"X-TTS-Engine": out.engine, "X-Audio-Duration": str(out.duration)}
    if out.seed is not None:
        headers["X-Seed"] = str(out.seed)
    return Response(content=out.data, media_type=out.media_type, headers=headers)


@router.post("/v1/audio/speech")
async def create_speech(req: SpeechRequest):
    try:
        out = await service.speak(req)
    except Exception as e:  # noqa: BLE001
        raise http_error(e) from e
    return _audio(out)


@router.post("/v1/audio/speech/clone")
async def create_speech_clone(
    input: str = Form(...),
    reference_audio: UploadFile = File(...),
    reference_text: str | None = Form(None),
    language: str | None = Form(None),
    response_format: str = Form("mp3"),
    speed: float = Form(1.0),
):
    """Multipart convenience endpoint: upload a reference clip and get the cloned speech."""
    data = await reference_audio.read()
    try:
        req = SpeechRequest(model="qwen3-tts", input=input, response_format=response_format,  # type: ignore[arg-type]
                            speed=speed, language=language, reference_text=reference_text,
                            reference_audio=base64.b64encode(data).decode())
        out = await service.speak(req)
    except Exception as e:  # noqa: BLE001
        raise http_error(e) from e
    return _audio(out)


@router.post("/v1/audio/speech/batch", response_model=BatchResponse)
async def create_speech_batch(req: BatchRequest):
    return await _batch(req, service.speak_batch, "speech")


@router.post("/v1/audio/sound-effects")
async def create_sound_effect(req: SoundRequest):
    """Generate a sound effect from a text prompt (stereo)."""
    try:
        out = await service.sound(req)
    except Exception as e:  # noqa: BLE001
        raise http_error(e) from e
    return _audio(out)


@router.post("/v1/audio/sound-effects/batch", response_model=BatchResponse)
async def create_sound_effect_batch(req: SoundBatchRequest):
    return await _batch(req, service.sound_batch, "sound_effects")


@router.post(TRANSCRIPTIONS)
async def create_transcription(
    request: Request,
    file: UploadFile | None = File(None, description="Audio or video file"),
    url: str | None = Form(None, description="Instead of file: link to a video or podcast episode (needs the yt-dlp add-on)"),
    model: str | None = Form(None, description="whisper-1 (-> the default ASR engine), or an ASR model from /v1/models"),
    language: str | None = Form(None, description="e.g. en, zh, Japanese. Detected when omitted"),
    response_format: str = Form("json", description="json, text, srt, vtt or verbose_json"),
    timestamp_granularities: list[str] | None = Form(
        None, alias="timestamp_granularities[]", description="For verbose_json: segment (default) and/or word"),
):
    """Speech to text (OpenAI-compatible), for recordings of any length up to ASR_MAX_MINUTES."""
    try:
        check_transcript_format(response_format)
        wanted = timestamp_granularities or ["segment"]
        if unknown := set(wanted) - {"segment", "word"}:
            raise UserError(f"unsupported timestamp_granularities {sorted(unknown)}. Use segment and word")
        out = await until_disconnect(request, service.transcribe(
            file.file if file else None, model, language, url, timestamps=response_format in TIMED_FORMATS))
    except Exception as e:  # noqa: BLE001
        raise http_error(e) from e
    if response_format == "text":
        return PlainTextResponse(out.text)
    if response_format == "srt":
        return PlainTextResponse(out.subtitles("srt"), media_type="application/x-subrip")
    if response_format == "vtt":
        return PlainTextResponse(out.subtitles("vtt"), media_type="text/vtt")
    res = {"text": out.text, "language": out.language, "duration": out.duration, "model": out.engine}
    if response_format == "verbose_json":
        res = {"task": "transcribe", **res, **({"segments": out.segments} if "segment" in wanted else {}),
               **({"words": out.words} if "word" in wanted else {})}
    return res


@router.post("/v1/video/downloads")
async def download_video(request: Request, url: str = Form(..., description="Link of one video, e.g. on YouTube")):
    """Download the video behind a link (up to 1080p). Returns a link to the file, which is kept for a day. Needs the
    yt-dlp add-on."""
    try:
        return await until_disconnect(request, service.download_video(url))
    except Exception as e:  # noqa: BLE001
        raise http_error(e) from e


async def _batch(req: BatchRequest | SoundBatchRequest, run, kind: str):
    if not req.items:
        raise HTTPException(400, "items is empty")
    try:
        outs = await run(list(req.items))
    except Exception as e:  # noqa: BLE001
        raise http_error(e) from e

    results = []
    for i, (item, out) in enumerate(zip(req.items, outs)):
        rid = item.id or str(i)
        if isinstance(out, Exception):
            results.append(BatchResultItem(id=rid, index=i, ok=False, error=str(out)))
        else:
            results.append(BatchResultItem(
                id=rid, index=i, ok=True, engine=out.engine, response_format=out.fmt, duration=out.duration,
                seed=out.seed, audio_base64=base64.b64encode(out.data).decode() if req.output == "json" else None))

    if req.output == "zip":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            for r, out in zip(results, outs):
                if r.ok:
                    name = re.sub(r"[^\w.-]", "_", r.id)  # ids come from the client; keep them out of paths
                    zf.writestr(f"{r.index:04d}_{name}.{r.response_format}", out.data)
            zf.writestr("manifest.json", json.dumps([r.model_dump(exclude_none=True) for r in results], indent=2))
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{kind}_batch.zip"'})
    return BatchResponse(object=f"audio.{kind}.batch", results=results)  # type: ignore[arg-type]


@router.get("/v1/models")
async def list_models():
    """All models with description, license, supported languages and capabilities."""
    return {"object": "list", "data": await service.list_models()}


@router.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    try:
        engine = service.resolve_model_id(model_id)
        return await service.describe_model(engine)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(404, str(e)) from e


@router.get("/v1/audio/languages")
async def list_languages():
    """Language code -> list of models that can speak it."""
    langs: dict[str, list[str]] = {}
    for m in await service.list_models():
        if m.get("type") in ("sound", "asr"):
            continue
        for lang in m.get("languages", []):
            langs.setdefault(lang, []).append(m["id"])
    return {"object": "list", "data": [{"language": k, "models": v} for k, v in sorted(langs.items())]}


@router.get("/v1/audio/voices")
async def list_voices(engine: str | None = None, language: str | None = None):
    """Filter by engine (qwen3, kokoro, edge, ..., clone) and/or language prefix (en, zh-TW, ...)."""
    try:
        eng = None if engine in (None, "clone") else service.resolve_model_id(engine)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, str(e)) from e
    voices = await service.list_voices(eng, language)
    if engine == "clone":
        voices = [v for v in voices if v.get("cloned")]
    return {"object": "list", "data": voices}


@router.post("/v1/audio/voices")
async def create_voice(
    request: Request,
    name: str = Form(...),
    audio: UploadFile = File(..., description="3-10s clean reference clip"),
    reference_text: str | None = Form(None),
    language: str | None = Form(None),
    description: str | None = Form(None),
    overwrite: bool = Form(False),
):
    try:
        meta = await until_disconnect(request, service.create_voice(
            name, await audio.read(), reference_text, language, description, overwrite))
    except Exception as e:  # noqa: BLE001
        raise http_error(e) from e
    return meta


@router.delete("/v1/audio/voices/{name}")
async def delete_voice(name: str):
    try:
        ok = service.delete_voice(name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not ok:
        raise HTTPException(404, f"voice '{name}' not found")
    return {"deleted": name}


@router.get("/files/{fid}")
async def get_file(fid: str):
    path = (settings.outputs_dir / fid).resolve()
    if path.parent != settings.outputs_dir.resolve() or not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path)


@router.get("/health")
async def health():
    return service.health()
