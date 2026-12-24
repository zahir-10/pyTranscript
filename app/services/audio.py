"""Audio conversion and streaming encoders (WAV/PCM in-process, compressed via ffmpeg)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import struct
from collections.abc import AsyncIterator
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)

MEDIA_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "aac": "audio/aac",
}
FFMPEG_FORMATS = frozenset({"mp3", "opus", "flac", "aac"})


# ---------------------------------------------------------------- conversions
def float_to_pcm16(audio: np.ndarray) -> bytes:
    """float32 [-1, 1] mono -> little-endian signed 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def pcm16_to_float(data: bytes) -> np.ndarray:
    if len(data) % 2:
        raise ValueError("pcm_s16le payload length must be a multiple of 2 bytes")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def pcm_f32_to_float(data: bytes) -> np.ndarray:
    if len(data) % 4:
        raise ValueError("pcm_f32le payload length must be a multiple of 4 bytes")
    return np.frombuffer(data, dtype="<f4").astype(np.float32)


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resampler. Good enough for ASR input; send 16 kHz to skip it."""
    if src_rate == dst_rate or audio.size == 0:
        return audio
    n_out = int(round(audio.size * dst_rate / src_rate))
    x_old = np.arange(audio.size, dtype=np.float64) / src_rate
    x_new = np.arange(n_out, dtype=np.float64) / dst_rate
    return np.interp(x_new, x_old, audio).astype(np.float32)


# ------------------------------------------------------------------------ WAV
def wav_header(sample_rate: int, data_size: int | None = None, channels: int = 1, bits: int = 16) -> bytes:
    """RIFF/WAV header. With data_size=None the sizes are set to the max value, which
    players treat as "unknown length", so it can be streamed before the audio is done."""
    byte_rate = sample_rate * channels * bits // 8
    block_align = channels * bits // 8
    if data_size is None:
        riff_size, data_len = 0xFFFFFFFF, 0xFFFFFFFF
    else:
        riff_size, data_len = 36 + data_size, data_size
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", riff_size, b"WAVE",
        b"fmt ", 16, 1, channels, sample_rate, byte_rate, block_align, bits,
        b"data", data_len,
    )


# --------------------------------------------------------------------- ffmpeg
@lru_cache(maxsize=8)
def ffmpeg_available(path: str = "ffmpeg") -> bool:
    return shutil.which(path) is not None


def _ffmpeg_output_args(fmt: str, bitrate: str) -> list[str]:
    if fmt == "mp3":
        return ["-c:a", "libmp3lame", "-b:a", bitrate, "-write_xing", "0", "-f", "mp3"]
    if fmt == "opus":
        return ["-c:a", "libopus", "-b:a", "48k", "-f", "ogg"]
    if fmt == "aac":
        return ["-c:a", "aac", "-b:a", bitrate, "-f", "adts"]
    if fmt == "flac":
        return ["-c:a", "flac", "-f", "flac"]
    raise ValueError(f"Unsupported ffmpeg format: {fmt}")


async def _ffmpeg_encode(
    pcm_chunks: AsyncIterator[bytes], fmt: str, sample_rate: int, ffmpeg_path: str, bitrate: str
) -> AsyncIterator[bytes]:
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_path, "-hide_banner", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
        *_ffmpeg_output_args(fmt, bitrate),
        "-flush_packets", "1", "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin and proc.stdout and proc.stderr

    async def feed() -> None:
        try:
            async for chunk in pcm_chunks:
                proc.stdin.write(chunk)
                await proc.stdin.drain()
        finally:
            with contextlib.suppress(Exception):
                await pcm_chunks.aclose()  # type: ignore[attr-defined]
            with contextlib.suppress(Exception):
                proc.stdin.close()
                await proc.stdin.wait_closed()

    feeder = asyncio.create_task(feed())
    try:
        while True:
            data = await proc.stdout.read(16384)
            if not data:
                break
            yield data
        await feeder  # surface synthesis errors
        if await proc.wait() != 0:
            err = (await proc.stderr.read()).decode(errors="replace").strip()
            logger.error("ffmpeg exited with %s: %s", proc.returncode, err)
    finally:
        if not feeder.done():
            feeder.cancel()
            with contextlib.suppress(BaseException):
                await feeder
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()


async def encode_audio_stream(
    pcm_chunks: AsyncIterator[bytes],
    fmt: str,
    sample_rate: int,
    *,
    ffmpeg_path: str = "ffmpeg",
    bitrate: str = "128k",
) -> AsyncIterator[bytes]:
    """Turn an async stream of PCM16 mono chunks into a stream of encoded bytes."""
    if fmt in FFMPEG_FORMATS:
        async for data in _ffmpeg_encode(pcm_chunks, fmt, sample_rate, ffmpeg_path, bitrate):
            yield data
        return

    if fmt not in ("pcm", "wav"):
        raise ValueError(f"Unsupported audio format: {fmt}")
    try:
        if fmt == "wav":
            yield wav_header(sample_rate)
        async for chunk in pcm_chunks:
            yield chunk
    finally:
        with contextlib.suppress(Exception):
            await pcm_chunks.aclose()  # type: ignore[attr-defined]
