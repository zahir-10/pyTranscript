"""Real-time transcription state for one WebSocket connection.

Strategy (simple, robust, works with any Whisper model):
  * Incoming PCM is converted to float32 16 kHz and appended to the current
    utterance buffer.
  * Silero VAD runs over the buffer. While the speaker is talking, the buffer is
    re-transcribed every `partial_interval` with a fast greedy decode -> "partial".
  * When trailing silence exceeds `endpoint_silence` (or the client sends
    "flush"/"end", or the utterance reaches `max_utterance`), the utterance is
    transcribed once more with full beam search -> "final", and the buffer resets.
  * Leading silence is dropped, so idle connections cost almost nothing.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from app.services.audio import pcm16_to_float, pcm_f32_to_float, resample
from app.services.stt_engine import SAMPLE_RATE, STTEngine

SR = SAMPLE_RATE
_PRE_ROLL = int(0.2 * SR)  # audio kept before detected speech onset
_IDLE_KEEP = int(1.0 * SR)  # audio kept while no speech has been detected yet

Encoding = Literal["pcm_s16le", "pcm_f32le"]


@dataclass
class StreamConfig:
    language: str | None = None
    input_sample_rate: int = SR
    encoding: Encoding = "pcm_s16le"
    partials: bool = True
    partial_interval_s: float = 0.6
    endpoint_silence_s: float = 0.6
    max_utterance_s: float = 25.0
    vad_threshold: float = 0.5
    partial_beam_size: int = 1
    final_beam_size: int = 5


class StreamingTranscriber:
    def __init__(self, engine: STTEngine, config: StreamConfig) -> None:
        self.engine = engine
        self.config = config
        self._pending: list[np.ndarray] = []
        self._buffer = np.zeros(0, dtype=np.float32)
        self._offset = 0  # absolute sample index of _buffer[0]
        self._received = 0  # total samples received (16 kHz)
        self._utterance_id = 0
        self._last_partial_len = 0
        self._last_partial_text = ""
        self._partial_sent = False
        self._detected_language: str | None = None

    # ------------------------------------------------------------------ input
    def add_audio(self, payload: bytes) -> None:
        if self.config.encoding == "pcm_s16le":
            audio = pcm16_to_float(payload)
        else:
            audio = pcm_f32_to_float(payload)
        audio = resample(audio, self.config.input_sample_rate, SR)
        if audio.size:
            self._pending.append(audio)
            self._received += audio.size

    @property
    def has_pending_audio(self) -> bool:
        return bool(self._pending)

    @property
    def received_seconds(self) -> float:
        return round(self._received / SR, 3)

    # ---------------------------------------------------------------- process
    async def process(self, *, flush: bool = False) -> list[dict[str, Any]]:
        """Consume pending audio and return events to send to the client."""
        if self._pending:
            # Only this coroutine touches _buffer; add_audio only appends to _pending,
            # so indexes computed below stay valid across the awaits.
            self._buffer = np.concatenate([self._buffer, *self._pending])
            self._pending.clear()

        buf = self._buffer
        if buf.size == 0:
            return []

        stamps = await asyncio.to_thread(
            self.engine.speech_timestamps,
            buf,
            threshold=self.config.vad_threshold,
            min_silence_ms=int(min(300, self.config.endpoint_silence_s * 1000)),
        )

        if not stamps:
            if flush:
                return self._finish_utterance(buf.size, None, "", None)
            if buf.size > _IDLE_KEEP:
                self._advance(buf.size - _IDLE_KEEP)
            return []

        trailing_silence = (buf.size - stamps[-1]["end"]) / SR
        if flush or trailing_silence >= self.config.endpoint_silence_s:
            return await self._finalize(buf, stamps, cut=buf.size)

        if buf.size / SR >= self.config.max_utterance_s:
            # Cut at the longest pause we have; otherwise force-cut everything.
            cut = buf.size
            if len(stamps) > 1:
                gaps = [(stamps[i + 1]["start"] - stamps[i]["end"], i) for i in range(len(stamps) - 1)]
                _, i = max(gaps)
                cut = (stamps[i]["end"] + stamps[i + 1]["start"]) // 2
            return await self._finalize(buf, stamps, cut=cut)

        if self.config.partials and (buf.size - self._last_partial_len) / SR >= self.config.partial_interval_s:
            return await self._partial(buf, stamps)
        return []

    async def _partial(self, buf: np.ndarray, stamps: list[dict[str, int]]) -> list[dict[str, Any]]:
        start = max(0, stamps[0]["start"] - _PRE_ROLL)
        self._last_partial_len = buf.size
        result = await self.engine.transcribe_async(
            buf[start:],
            language=self.config.language or self._detected_language,
            beam_size=self.config.partial_beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = result.speech_text()
        if not text or text == self._last_partial_text:
            return []
        self._last_partial_text = text
        self._partial_sent = True
        return [{"type": "partial", "utterance_id": self._utterance_id, "text": text}]

    async def _finalize(self, buf: np.ndarray, stamps: list[dict[str, int]], cut: int) -> list[dict[str, Any]]:
        start = max(0, stamps[0]["start"] - _PRE_ROLL)
        speech_end = max((s["end"] for s in stamps if s["end"] <= cut), default=cut)
        result = await self.engine.transcribe_async(
            buf[start:cut],
            language=self.config.language,
            beam_size=self.config.final_beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        if result.language:
            self._detected_language = result.language
        return self._finish_utterance(cut, (start, speech_end), result.speech_text(), result.language)

    def _finish_utterance(
        self, cut: int, span: tuple[int, int] | None, text: str, language: str | None
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        # Always close an utterance the client has seen partials for, even if empty.
        if text or self._partial_sent:
            start, end = span if span else (0, cut)
            events.append(
                {
                    "type": "final",
                    "utterance_id": self._utterance_id,
                    "text": text,
                    "language": language,
                    "start": round((self._offset + start) / SR, 3),
                    "end": round((self._offset + end) / SR, 3),
                }
            )
            self._utterance_id += 1
        self._advance(cut)
        self._last_partial_len = 0
        self._last_partial_text = ""
        self._partial_sent = False
        return events

    def _advance(self, samples: int) -> None:
        self._buffer = self._buffer[samples:]
        self._offset += samples
