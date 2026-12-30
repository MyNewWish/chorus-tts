from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ResponseFormat = Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]


class SpeechRequest(BaseModel):
    """OpenAI `/v1/audio/speech` body plus optional extensions."""

    model: str = Field("tts-1", description="tts-1 | tts-1-hd | gpt-4o-mini-tts (-> DEFAULT_ENGINE), "
                       "or a model from /v1/models")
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
    """Items may use different models: they are grouped so that each model loads once, and results come
    back in the order of the items."""

    items: list[BatchItem]
    output: Literal["json", "zip"] = Field("json", description="json: base64 audio per item; zip: archive")


class SoundRequest(BaseModel):
    """`/v1/audio/sound-effects` body."""

    prompt: str = Field(..., description="The sound to generate, in English, e.g. 'glass shattering on a stone floor'")
    model: str | None = Field(None, description="stable-audio-3-sfx (default) or stable-audio-open")
    duration: float = Field(5.0, ge=1, description="Seconds, at least 1 (shorter clips come out as noise); at most 120 for stable-audio-3-sfx and 47 for "
                            "stable-audio-open")
    seed: int | None = Field(None, ge=0, lt=2**32, description="Same seed and settings, same sound. Random when "
                             "omitted; the one used is returned")
    negative_prompt: str | None = Field(None, description="What to avoid, e.g. 'music, voices'")
    response_format: Literal["mp3", "opus", "aac", "flac", "wav"] = "mp3"
    options: dict[str, Any] | None = Field(None, description="{steps, cfg_scale}")


class SoundBatchItem(SoundRequest):
    id: str | None = None


class SoundBatchRequest(BaseModel):
    items: list[SoundBatchItem]
    output: Literal["json", "zip"] = Field("json", description="json: base64 audio per item; zip: archive")


class BatchResultItem(BaseModel):
    id: str
    index: int
    ok: bool
    engine: str | None = None
    response_format: str | None = None
    duration: float | None = None
    seed: int | None = None
    audio_base64: str | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    object: Literal["audio.speech.batch", "audio.sound_effects.batch"] = "audio.speech.batch"
    results: list[BatchResultItem]
