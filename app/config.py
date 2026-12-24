"""Application configuration loaded from environment variables / `.env`."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

VERSION = "1.0.0"


def _split_csv(value: Any) -> Any:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ service
    app_name: str = "Voice API"
    log_level: str = "INFO"
    docs_enabled: bool = True

    # ----------------------------------------------------------------- security
    # Comma-separated list in the environment: API_KEYS=key1,key2
    api_keys: Annotated[list[str], NoDecode] = Field(default_factory=list)
    require_auth: bool = True
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["*"])
    # Token bucket per API key (or per client IP when auth is disabled). 0 disables.
    rate_limit_per_minute: int = Field(120, ge=0)
    # Max burst size; 0 means "same as rate_limit_per_minute".
    rate_limit_burst: int = Field(0, ge=0)

    # ----------------------------------------------------------------- hardware
    # auto = CUDA when available, otherwise CPU. "cuda" falls back to CPU with a warning.
    device: Literal["auto", "cuda", "cpu"] = "auto"
    preload_models: bool = True
    # When True, wait for model preloading before accepting HTTP traffic.
    # Default False lets the server bind immediately and report loading state on /health.
    preload_blocking: bool = False
    # Where model weights are cached (defaults to the Hugging Face cache / HF_HOME).
    model_cache_dir: str | None = None

    # ---------------------------------------------------------------------- STT
    enable_stt: bool = True
    stt_model: str = "large-v3-turbo"  # or distil-large-v3, small, medium, ...
    stt_compute_type: str = "auto"  # auto -> float16 on GPU, int8 on CPU
    stt_cpu_threads: int = Field(0, ge=0)  # 0 = library default
    stt_num_workers: int = Field(1, ge=1)
    stt_beam_size: int = Field(5, ge=1, le=10)
    stt_vad_filter: bool = True
    stt_vad_min_silence_ms: int = Field(500, ge=0)
    stt_max_concurrency: int = Field(2, ge=1)
    stt_max_upload_mb: float = Field(100.0, gt=0)

    # ------------------------------------------------------------ streaming STT
    stream_partial_interval_ms: int = Field(600, ge=100)
    stream_endpoint_silence_ms: int = Field(600, ge=100)
    stream_max_utterance_s: float = Field(25.0, ge=2.0, le=30.0)
    stream_max_session_s: int = Field(3600, ge=10)
    stream_idle_timeout_s: int = Field(60, ge=5)
    stream_vad_threshold: float = Field(0.5, gt=0.0, lt=1.0)
    stream_partial_beam_size: int = Field(1, ge=1, le=10)

    # ---------------------------------------------------------------------- TTS
    enable_tts: bool = True
    tts_engine: str = "kokoro"
    tts_model_repo: str = "hexgrad/Kokoro-82M"
    # Kokoro language codes to enable: a=US English, b=UK English, e=Spanish,
    # f=French, h=Hindi, i=Italian, j=Japanese, p=Portuguese (BR), z=Mandarin.
    # Non-English languages need extra misaki extras (see README).
    tts_languages: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["a", "b"])
    tts_default_voice: str = "af_heart"
    tts_max_chars: int = Field(5000, ge=1)
    tts_max_concurrency: int = Field(2, ge=1)
    tts_cpu_threads: int = Field(0, ge=0)  # 0 = safe auto (1 on macOS CPU, capped on Linux CPU)
    tts_preload_voices: bool = True
    tts_warmup: bool = True

    # -------------------------------------------------------------------- audio
    ffmpeg_path: str = "ffmpeg"
    mp3_bitrate: str = "128k"

    @field_validator("api_keys", "cors_origins", "tts_languages", mode="before")
    @classmethod
    def _parse_csv(cls, value: Any) -> Any:
        return _split_csv(value)

    @property
    def stt_max_upload_bytes(self) -> int:
        return int(self.stt_max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
