"""Text-to-speech engines behind a small adapter interface.

Adding a new engine (e.g. Chatterbox or F5-TTS for zero-shot cloning):

    class ChatterboxEngine(TTSEngine):
        name = "chatterbox"
        sample_rate = 24000
        supports_voice_cloning = True

        def load(self) -> None:
            from chatterbox.tts import ChatterboxTTS
            self._model = ChatterboxTTS.from_pretrained(device=torch_device(self.settings.device))
            self.device = ...
            self._loaded = True

        def list_voices(self) -> list[Voice]:
            ...  # e.g. reference clips found in a voices/ directory

        def generate(self, text, voice, speed, cancel):
            for sentence in split_sentences(text):
                if cancel.is_set():
                    return
                wav = self._model.generate(sentence, audio_prompt_path=self._ref_path(voice))
                yield wav.squeeze().cpu().numpy()

    register_tts_engine("chatterbox", ChatterboxEngine)   # then TTS_ENGINE=chatterbox

Routers only depend on `TTSEngine`, so nothing else changes.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from app.config import Settings
from app.services.audio import float_to_pcm16
from app.services.concurrency import ModelLifecycleMixin, iterate_in_thread
from app.services.device import torch_device

logger = logging.getLogger(__name__)


class UnknownVoiceError(ValueError):
    pass


@dataclass(frozen=True)
class Voice:
    id: str
    name: str
    gender: str
    accent: str
    language: str
    engine: str
    preview_text: str


class TTSEngine(ModelLifecycleMixin, ABC):
    """Base adapter. Subclasses implement `load`, `list_voices` and `generate`."""

    name: ClassVar[str] = "base"
    sample_rate: ClassVar[int] = 24000
    supports_voice_cloning: ClassVar[bool] = False
    # OpenAI voice names -> engine voice IDs, so OpenAI clients work unchanged.
    voice_aliases: ClassVar[dict[str, str]] = {}

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = "cpu"
        self._loaded = False
        self._init_lifecycle()
        self._semaphore = asyncio.Semaphore(settings.tts_max_concurrency)

    # ---------------------------------------------------------------- lifecycle
    @property
    def loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Load weights (blocking). Must set `self._loaded = True` on success."""

    def unload(self) -> None:
        self._loaded = False
        self._reset_lifecycle()

    # ------------------------------------------------------------------- voices
    @abstractmethod
    def list_voices(self) -> list[Voice]: ...

    @property
    def default_voice(self) -> str:
        return self.settings.tts_default_voice

    def get_voice(self, voice_id: str) -> Voice | None:
        return next((v for v in self.list_voices() if v.id == voice_id), None)

    def resolve_voice(self, requested: str | None) -> str:
        voice_id = (requested or self.default_voice).strip()
        voice_id = self.voice_aliases.get(voice_id.lower(), voice_id)
        if self.get_voice(voice_id) is None:
            raise UnknownVoiceError(f"Unknown voice '{requested}'. See GET /v1/voices for available voices.")
        return voice_id

    def aliases_for(self, voice_id: str) -> list[str]:
        return sorted(alias for alias, target in self.voice_aliases.items() if target == voice_id)

    # --------------------------------------------------------------- synthesis
    @abstractmethod
    def generate(self, text: str, voice: str, speed: float, cancel: threading.Event) -> Iterator[np.ndarray]:
        """Blocking generator of float32 mono chunks at `sample_rate`.

        Yield as soon as each chunk (e.g. sentence) is ready to keep time-to-first-byte
        low, and stop promptly when `cancel` is set.
        """

    async def stream_pcm16(self, text: str, voice: str, speed: float = 1.0) -> AsyncIterator[bytes]:
        """Async stream of PCM16 chunks; at most `tts_max_concurrency` run at once."""
        async with self._semaphore:
            chunks = iterate_in_thread(lambda cancel: self.generate(text, voice, speed, cancel))
            try:
                async for chunk in chunks:
                    if chunk.size:
                        yield float_to_pcm16(chunk)
            finally:
                await chunks.aclose()

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "status": self.status,
            "loaded": self.loaded,
            "error": self.load_error,
            "device": self.device,
            "sample_rate": self.sample_rate,
            "default_voice": self.default_voice,
            "voice_cloning": self.supports_voice_cloning,
            "load_seconds": self.load_seconds,
        }


# =============================================================================
# Kokoro-82M
# =============================================================================
_KOKORO_LANGS: dict[str, tuple[str, str]] = {
    "a": ("en-US", "American"),
    "b": ("en-GB", "British"),
    "e": ("es", "Spanish"),
    "f": ("fr-FR", "French"),
    "h": ("hi", "Hindi"),
    "i": ("it", "Italian"),
    "j": ("ja", "Japanese"),
    "p": ("pt-BR", "Brazilian Portuguese"),
    "z": ("zh", "Mandarin Chinese"),
}

_PREVIEW_TEXT: dict[str, str] = {
    "a": "Hello! This is a preview of my voice. I hope you like how I sound.",
    "b": "Hello! This is a preview of my voice. I hope you like how I sound.",
    "e": "¡Hola! Esta es una muestra de mi voz.",
    "f": "Bonjour ! Voici un aperçu de ma voix.",
    "h": "नमस्ते! यह मेरी आवाज़ का एक नमूना है।",
    "i": "Ciao! Questa è un'anteprima della mia voce.",
    "j": "こんにちは！これは私の声のサンプルです。",
    "p": "Olá! Esta é uma prévia da minha voz.",
    "z": "你好！这是我的声音示例。",
}

KOKORO_VOICE_IDS: tuple[str, ...] = (
    # American English
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole",
    "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
    "am_puck", "am_santa",
    # British English
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
    # Other languages
    "ef_dora", "em_alex", "em_santa",
    "ff_siwis",
    "hf_alpha", "hf_beta", "hm_omega", "hm_psi",
    "if_sara", "im_nicola",
    "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo",
    "pf_dora", "pm_alex", "pm_santa",
    "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
    "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang",
)


def _kokoro_voice(voice_id: str) -> Voice:
    lang = voice_id[0]
    language, accent = _KOKORO_LANGS[lang]
    return Voice(
        id=voice_id,
        name=voice_id.split("_", 1)[1].replace("_", " ").title(),
        gender="female" if voice_id[1] == "f" else "male",
        accent=accent,
        language=language,
        engine="kokoro",
        preview_text=_PREVIEW_TEXT[lang],
    )


class KokoroEngine(TTSEngine):
    """Kokoro-82M: small, fast, natural-sounding; 24 kHz output."""

    name = "kokoro"
    sample_rate = 24000
    voice_aliases = {
        "alloy": "af_alloy",
        "ash": "am_adam",
        "coral": "af_heart",
        "echo": "am_echo",
        "fable": "bm_fable",
        "nova": "af_nova",
        "onyx": "am_onyx",
        "sage": "af_sarah",
        "shimmer": "af_bella",
    }
    # Split on newlines and sentence ends: each piece is synthesized and streamed on
    # its own, so the first audio arrives after one sentence instead of the whole text.
    SPLIT_PATTERN = r"\n+|(?<=[.!?;:。！？])\s+"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        unknown = [code for code in settings.tts_languages if code not in _KOKORO_LANGS]
        if unknown:
            raise ValueError(f"Unsupported Kokoro language codes: {unknown}. Valid: {sorted(_KOKORO_LANGS)}")
        self.languages = list(dict.fromkeys(settings.tts_languages))
        self._voices = [_kokoro_voice(v) for v in KOKORO_VOICE_IDS if v[0] in self.languages]
        self._model: Any = None
        self._pipelines: dict[str, Any] = {}
        self._voice_lock = threading.Lock()

    def list_voices(self) -> list[Voice]:
        return self._voices

    def resolve_voice(self, requested: str | None) -> str:
        voice_id = super().resolve_voice(requested)
        # Aliases may point at a voice whose language is disabled.
        if voice_id[0] not in self.languages:
            raise UnknownVoiceError(f"Voice '{voice_id}' needs TTS language '{voice_id[0]}', which is not enabled.")
        return voice_id

    def _configure_cpu_threads(self, torch_mod: Any) -> None:
        if self.device != "cpu":
            return
        if self.settings.tts_cpu_threads > 0:
            threads = self.settings.tts_cpu_threads
        elif sys.platform == "darwin":
            # Avoid OpenMP thread-pool deadlocks when ctranslate2 and torch coexist on macOS.
            threads = 1
        else:
            threads = min(4, os.cpu_count() or 1)
        torch_mod.set_num_threads(threads)

    def load(self) -> None:
        logger.info("Kokoro initialization started")
        try:
            import torch
            from kokoro import KModel, KPipeline

            self.device = torch_device(self.settings.device)
            self._configure_cpu_threads(torch)

            repo = self.settings.tts_model_repo
            logger.info(
                "Loading Kokoro model (%s on %s, languages=%s, torch_threads=%d)",
                repo,
                self.device,
                self.languages,
                torch.get_num_threads(),
            )
            model = KModel(repo_id=repo).to(self.device).eval()
            logger.info("Kokoro model loaded")

            logger.info("Creating language pipeline (languages=%s)", self.languages)
            pipelines = {lang: KPipeline(lang_code=lang, repo_id=repo, model=model) for lang in self.languages}
            logger.info("Language pipeline created")

            self._model, self._pipelines = model, pipelines

            default = self.resolve_voice(None)
            if self.settings.tts_preload_voices:
                logger.info("Preloading voices (%d voices)", len(self._voices))
                for voice in self._voices:
                    try:
                        with self._voice_lock:
                            pipelines[voice.id[0]].load_voice(voice.id)
                    except Exception as exc:  # a missing optional voice must not block startup
                        logger.warning("Could not preload voice %s: %s", voice.id, exc)
                logger.info("Voice preload completed")
            else:
                logger.info("Preloading voices (default voice %s only)", default)
                try:
                    with self._voice_lock:
                        pipelines[default[0]].load_voice(default)
                except Exception as exc:
                    logger.warning("Could not preload default voice %s: %s", default, exc)
                logger.info("Voice preload completed")

            if self.settings.tts_warmup:
                logger.info("Running warm-up inference")
                try:
                    for _ in self.generate("Warming up.", default, 1.0, threading.Event()):
                        pass
                    logger.info("Warm-up inference completed")
                except Exception:
                    logger.exception("Kokoro warm-up inference failed; continuing without warm-up")
            else:
                logger.info("Warm-up inference skipped (TTS_WARMUP=false)")

            self._loaded = True
            logger.info("Kokoro initialization completed (%d voices)", len(self._voices))
        except Exception:
            self._loaded = False
            self._pipelines.clear()
            self._model = None
            logger.exception("Kokoro initialization failed")
            raise

    def unload(self) -> None:
        super().unload()
        self._pipelines.clear()
        self._model = None

    def generate(self, text: str, voice: str, speed: float, cancel: threading.Event) -> Iterator[np.ndarray]:
        if not self._pipelines or self._model is None:
            raise RuntimeError("TTS model is not loaded")
        pipeline = self._pipelines[voice[0]]
        if voice not in pipeline.voices:
            with self._voice_lock:
                pipeline.load_voice(voice)
        import torch

        with torch.no_grad():
            for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=speed, split_pattern=self.SPLIT_PATTERN):
                if cancel.is_set():
                    return
                if audio is None:
                    continue
                if hasattr(audio, "detach"):
                    audio = audio.detach().float().cpu().numpy()
                yield np.asarray(audio, dtype=np.float32).reshape(-1)


# =============================================================================
# Registry / factory
# =============================================================================
_ENGINES: dict[str, type[TTSEngine]] = {"kokoro": KokoroEngine}


def register_tts_engine(name: str, engine_cls: type[TTSEngine]) -> None:
    _ENGINES[name.lower()] = engine_cls


def create_tts_engine(settings: Settings) -> TTSEngine:
    try:
        engine_cls = _ENGINES[settings.tts_engine.lower()]
    except KeyError:
        raise ValueError(f"Unknown TTS_ENGINE '{settings.tts_engine}'. Registered: {sorted(_ENGINES)}") from None
    return engine_cls(settings)
