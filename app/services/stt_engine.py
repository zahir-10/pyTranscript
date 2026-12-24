"""Speech-to-text with faster-whisper (CTranslate2) + Silero VAD."""

from __future__ import annotations

import asyncio
import gc
import io
import logging
import time
from dataclasses import dataclass, field
from typing import Any, BinaryIO

import numpy as np

from app.config import Settings
from app.services.concurrency import ModelLifecycleMixin
from app.services.device import ctranslate2_device

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
# Languages written without spaces between words.
_NO_SPACE_LANGUAGES = frozenset({"zh", "ja", "th", "lo", "my", "km", "yue", "bo"})


def normalize_language(language: str | None) -> str | None:
    """'en-US' -> 'en'; '', 'auto' -> None (auto-detect)."""
    if not language:
        return None
    language = language.strip().lower().replace("_", "-").split("-")[0]
    return None if language in ("", "auto") else language


def join_segments(texts: list[str], language: str | None) -> str:
    parts = [t.strip() for t in texts if t and t.strip()]
    return ("" if language in _NO_SPACE_LANGUAGES else " ").join(parts)


def _decode_audio(input_file: str | BinaryIO, sampling_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode audio via PyAV without `metadata_errors` (removed in PyAV 19+)."""
    import av
    from faster_whisper.audio import _group_frames, _ignore_invalid_frames, _resample_frames

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sampling_rate)
    raw_buffer = io.BytesIO()
    dtype = None
    with av.open(input_file, mode="r") as container:
        frames = container.decode(audio=0)
        frames = _ignore_invalid_frames(frames)
        frames = _group_frames(frames, 500000)
        frames = _resample_frames(frames, resampler)
        for frame in frames:
            array = frame.to_ndarray()
            dtype = array.dtype
            raw_buffer.write(array)
    del resampler
    gc.collect()
    if dtype is None:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw_buffer.getbuffer(), dtype=dtype).astype(np.float32) / 32768.0


@dataclass
class TranscriptionResult:
    text: str
    language: str | None
    language_probability: float | None
    duration: float
    duration_after_vad: float | None = None
    segments: list[dict[str, Any]] = field(default_factory=list)

    def speech_text(self, max_no_speech_prob: float = 0.6, min_avg_logprob: float = -1.0) -> str:
        """Text without segments that look like Whisper hallucinations on non-speech."""
        kept = [
            s["text"]
            for s in self.segments
            if not (s.get("no_speech_prob", 0.0) > max_no_speech_prob and s.get("avg_logprob", 0.0) < min_avg_logprob)
        ]
        return join_segments(kept, self.language)


class STTEngine(ModelLifecycleMixin):
    name = "faster-whisper"
    sample_rate = SAMPLE_RATE

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model: Any = None
        self.device = "cpu"
        self.compute_type: str | None = None
        self._init_lifecycle()
        self._semaphore = asyncio.Semaphore(settings.stt_max_concurrency)

    # ---------------------------------------------------------------- lifecycle
    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel

            started = time.perf_counter()
            self.device = ctranslate2_device(self.settings.device)
            compute_type = self.settings.stt_compute_type
            if compute_type == "auto":
                compute_type = "float16" if self.device == "cuda" else "int8"

            logger.info("Loading faster-whisper '%s' on %s (%s)", self.settings.stt_model, self.device, compute_type)
            kwargs = dict(
                device=self.device,
                cpu_threads=self.settings.stt_cpu_threads,
                num_workers=self.settings.stt_num_workers,
                download_root=self.settings.model_cache_dir,
            )
            try:
                model = WhisperModel(self.settings.stt_model, compute_type=compute_type, **kwargs)
            except ValueError as exc:
                # e.g. float16 on an old GPU: let CTranslate2 pick a supported type.
                logger.warning("compute_type=%s unsupported (%s); retrying with 'default'", compute_type, exc)
                compute_type = "default"
                model = WhisperModel(self.settings.stt_model, compute_type=compute_type, **kwargs)

            self.model, self.compute_type = model, compute_type
            # Warm up the decoder and the VAD model so the first request is not slow.
            silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
            self.transcribe(silence, language="en", beam_size=1, vad_filter=False)
            self.speech_timestamps(silence)
            self.load_seconds = round(time.perf_counter() - started, 2)
            logger.info("faster-whisper ready in %.1fs", self.load_seconds)
        except Exception:
            self.model = None
            logger.exception("faster-whisper initialization failed")
            raise

    def unload(self) -> None:
        self.model = None
        self._reset_lifecycle()

    # ------------------------------------------------------------ transcription
    def transcribe(
        self,
        audio: str | BinaryIO | np.ndarray,
        *,
        language: str | None = None,
        task: str = "transcribe",
        beam_size: int | None = None,
        vad_filter: bool | None = None,
        word_timestamps: bool = False,
        initial_prompt: str | None = None,
        temperature: float | None = None,
        condition_on_previous_text: bool = True,
    ) -> TranscriptionResult:
        """Blocking transcription. `audio` is a path, a file object, or float32 16 kHz mono."""
        if self.model is None:
            raise RuntimeError("STT model is not loaded")

        vad = self.settings.stt_vad_filter if vad_filter is None else vad_filter
        kwargs: dict[str, Any] = dict(
            language=normalize_language(language),
            task=task,
            beam_size=beam_size or self.settings.stt_beam_size,
            vad_filter=vad,
            word_timestamps=word_timestamps,
            initial_prompt=initial_prompt or None,
            condition_on_previous_text=condition_on_previous_text,
        )
        if vad:
            kwargs["vad_parameters"] = {"min_silence_duration_ms": self.settings.stt_vad_min_silence_ms}
        if temperature is not None:
            kwargs["temperature"] = temperature

        try:
            segments_iter, info = self.model.transcribe(audio, **kwargs)
        except TypeError as exc:
            if "metadata_errors" not in str(exc) or isinstance(audio, np.ndarray):
                raise
            if hasattr(audio, "seek"):
                audio.seek(0)
            segments_iter, info = self.model.transcribe(_decode_audio(audio), **kwargs)

        segments: list[dict[str, Any]] = []
        for seg in segments_iter:  # lazy generator: decoding happens here
            item: dict[str, Any] = {
                "id": seg.id,
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
                "avg_logprob": round(seg.avg_logprob, 4),
                "no_speech_prob": round(seg.no_speech_prob, 4),
                "compression_ratio": round(seg.compression_ratio, 4),
                "temperature": seg.temperature,
            }
            if word_timestamps and seg.words:
                item["words"] = [
                    {"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3), "probability": round(w.probability, 4)}
                    for w in seg.words
                ]
            segments.append(item)

        return TranscriptionResult(
            text=join_segments([s["text"] for s in segments], info.language),
            language=info.language,
            language_probability=round(info.language_probability, 4) if info.language_probability is not None else None,
            duration=round(info.duration, 3),
            duration_after_vad=round(info.duration_after_vad, 3) if getattr(info, "duration_after_vad", None) is not None else None,
            segments=segments,
        )

    async def transcribe_async(self, audio: str | BinaryIO | np.ndarray, **kwargs: Any) -> TranscriptionResult:
        """Run `transcribe` in a worker thread, at most `stt_max_concurrency` at a time."""
        async with self._semaphore:
            return await asyncio.to_thread(self.transcribe, audio, **kwargs)

    # ---------------------------------------------------------------------- VAD
    def speech_timestamps(
        self, audio: np.ndarray, *, threshold: float = 0.5, min_silence_ms: int = 300
    ) -> list[dict[str, int]]:
        """Silero VAD speech regions as [{'start': sample, 'end': sample}, ...] at 16 kHz."""
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        options = VadOptions(
            threshold=threshold,
            min_speech_duration_ms=120,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=100,
        )
        return get_speech_timestamps(audio, options)

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "status": self.status,
            "loaded": self.loaded,
            "error": self.load_error,
            "model": self.settings.stt_model,
            "device": self.device,
            "compute_type": self.compute_type,
            "vad_filter": self.settings.stt_vad_filter,
            "load_seconds": self.load_seconds,
        }
