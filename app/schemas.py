"""Pydantic request / response models (OpenAI- and ElevenLabs-style)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

AudioFormat = Literal["mp3", "wav", "pcm", "opus", "flac", "aac"]
TranscriptFormat = Literal["json", "verbose_json", "text", "srt", "vtt"]


# --------------------------------------------------------------------------- TTS
class SpeechRequest(BaseModel):
    """TTS request. Also accepts OpenAI field names (`input`, `response_format`)."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {"text": "Hello from your self-hosted voice API!", "voice": "af_heart", "speed": 1.0, "format": "mp3"}
        },
    )

    text: str = Field(
        ...,
        min_length=1,
        validation_alias=AliasChoices("text", "input"),
        description="Text to synthesize.",
    )
    voice: str | None = Field(None, description="Voice ID from /v1/voices. Defaults to the server default.")
    speed: float = Field(1.0, ge=0.5, le=2.0, description="Speaking rate multiplier.")
    format: AudioFormat = Field(
        "mp3",
        validation_alias=AliasChoices("format", "response_format"),
        description="mp3/opus/aac/flac need ffmpeg; wav and pcm (s16le mono) are always available.",
    )
    model: str | None = Field(None, description="Ignored; accepted for OpenAI SDK compatibility.")


class VoiceInfo(BaseModel):
    id: str
    name: str
    gender: Literal["female", "male", "neutral"]
    accent: str
    language: str = Field(..., description="BCP-47 language tag, e.g. en-US.")
    engine: str
    sample_rate: int
    preview_text: str
    preview_url: str = Field(..., description="GET this URL (with your API key) for a short audio sample.")
    aliases: list[str] = Field(default_factory=list, description="OpenAI voice names that map to this voice.")
    is_default: bool = False


class VoicesResponse(BaseModel):
    engine: str
    default_voice: str
    voices: list[VoiceInfo]


# --------------------------------------------------------------------------- STT
class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    probability: float


class TranscriptionSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    temperature: float | None = None
    words: list[WordTimestamp] | None = None


class TranscriptionResponse(BaseModel):
    text: str
    language: str | None
    language_probability: float | None = None
    duration: float = Field(..., description="Input audio duration in seconds.")
    duration_after_vad: float | None = Field(None, description="Seconds of audio left after VAD removed silence.")
    processing_time: float | None = Field(None, description="Server-side processing time in seconds.")
    segments: list[TranscriptionSegment]


# ------------------------------------------------------------------------ health
class HealthResponse(BaseModel):
    status: Literal["ok", "loading", "degraded"]
    api_status: Literal["ok"] = "ok"
    version: str
    uptime_seconds: float
    ffmpeg_available: bool
    device: dict[str, Any]
    models: dict[str, dict[str, Any] | None]


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: int
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
