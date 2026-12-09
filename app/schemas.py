from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ResponseFormat = Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]


class SpeechRequest(BaseModel):
    """OpenAI `/v1/audio/speech` body plus optional extensions."""

    model: str = Field("tts-1", description="tts-1 | tts-1-hd | gpt-4o-mini-tts (-> DEFAULT_ENGINE), "
                       "qwen3-tts, kokoro, edge-tts")
    input: str = Field(..., description="Text to synthesize")
    voice: str | None = Field(None, description="Preset voice, OpenAI voice name, or a saved cloned voice")
    response_format: ResponseFormat = "mp3"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    instructions: str | None = Field(None, description="Style/emotion prompt (Qwen3). With "
                                     "voice_design=true it describes the voice to create.")
    # ---- extensions ----
    language: str | None = Field(None, description="e.g. en, zh, ja, English, Auto")
    reference_audio: str | None = Field(None, description="Base64 / data URI / http(s) URL of a "
                                        "reference clip for zero-shot voice cloning")
    reference_text: str | None = Field(None, description="Transcript of reference_audio (improves cloning)")
    voice_design: bool = False
    options: dict[str, Any] | None = Field(None, description="Engine-specific options, e.g. chatterbox "
                                           "{exaggeration, cfg_weight, temperature}, indextts2 {emo_vector, "
                                           "emo_alpha}, f5 {nfe_step, cfg_strength}, piper {noise_scale}")


class BatchItem(SpeechRequest):
    id: str | None = None


class BatchRequest(BaseModel):
    items: list[BatchItem]
    output: Literal["json", "zip"] = Field("json", description="json: base64 audio per item; zip: archive")


class BatchResultItem(BaseModel):
    id: str
    index: int
    ok: bool
    engine: str | None = None
    response_format: str | None = None
    duration: float | None = None
    audio_base64: str | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    object: Literal["audio.speech.batch"] = "audio.speech.batch"
    results: list[BatchResultItem]
