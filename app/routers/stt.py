"""Speech-to-text endpoints: file transcription (REST) and real-time streaming (WebSocket)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from typing import Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import PlainTextResponse, Response

from app.auth import authorize, authorize_websocket
from app.config import Settings
from app.schemas import ErrorResponse, TranscriptFormat, TranscriptionResponse
from app.services.stream_session import StreamConfig, StreamingTranscriber
from app.services.stt_engine import STTEngine, TranscriptionResult

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/v1",
    tags=["Speech to Text"],
    dependencies=[Depends(authorize)],
    responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}},
)
# Separate router: WebSockets authenticate in the handler (HTTP security deps don't apply).
ws_router = APIRouter(prefix="/v1", tags=["Speech to Text"])

_MAX_WS_FRAME_BYTES = 1 << 20  # 1 MiB per audio frame
_WS_POLL_SECONDS = 0.15


async def get_stt_engine(request: Request) -> STTEngine:
    engine: STTEngine | None = request.app.state.stt_engine
    if engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Speech-to-text is disabled on this server.")
    try:
        await engine.ensure_loaded()
    except Exception as exc:
        logger.exception("STT model failed to load")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Speech-to-text model is unavailable.") from exc
    return engine


# ------------------------------------------------------------------ formatters
def _timestamp(seconds: float, sep: str) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(result: TranscriptionResult) -> str:
    blocks = [
        f"{i}\n{_timestamp(s['start'], ',')} --> {_timestamp(s['end'], ',')}\n{s['text']}\n"
        for i, s in enumerate(result.segments, start=1)
    ]
    return "\n".join(blocks)


def to_vtt(result: TranscriptionResult) -> str:
    blocks = [f"{_timestamp(s['start'], '.')} --> {_timestamp(s['end'], '.')}\n{s['text']}\n" for s in result.segments]
    return "WEBVTT\n\n" + "\n".join(blocks)


# ------------------------------------------------------------------------ REST
async def _transcribe_upload(
    request: Request,
    engine: STTEngine,
    file: UploadFile,
    *,
    task: Literal["transcribe", "translate"],
    language: str | None,
    prompt: str | None,
    response_format: str,
    temperature: float | None,
    word_timestamps: bool,
    vad_filter: bool | None,
) -> Any:
    settings: Settings = request.app.state.settings
    size = file.size
    if size is None:  # older Starlette: measure the spooled file
        file.file.seek(0, 2)
        size = file.file.tell()
    if size == 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty.")
    if size > settings.stt_max_upload_bytes:
        raise HTTPException(
            413,
            f"File is {size / 2**20:.1f} MB; the maximum is {settings.stt_max_upload_mb:g} MB.",
        )
    file.file.seek(0)

    started = time.perf_counter()
    try:
        # faster-whisper decodes any ffmpeg-supported container/codec via PyAV,
        # straight from the spooled upload (no extra copy to disk).
        result = await engine.transcribe_async(
            file.file,
            language=language,
            task=task,
            initial_prompt=prompt,
            temperature=temperature,
            word_timestamps=word_timestamps or response_format == "verbose_json",
            vad_filter=vad_filter,
        )
    except ValueError as exc:  # e.g. unsupported language code
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:
        if type(exc).__module__.split(".")[0] == "av":
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, "Could not decode the audio file. Is it a supported audio format?"
            ) from exc
        logger.exception("Transcription failed")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Transcription failed.") from exc
    elapsed = round(time.perf_counter() - started, 3)

    if response_format == "text":
        return PlainTextResponse(result.text)
    if response_format == "srt":
        return PlainTextResponse(to_srt(result), media_type="application/x-subrip")
    if response_format == "vtt":
        return Response(to_vtt(result), media_type="text/vtt")
    return TranscriptionResponse(
        text=result.text,
        language=result.language,
        language_probability=result.language_probability,
        duration=result.duration,
        duration_after_vad=result.duration_after_vad,
        processing_time=elapsed,
        segments=result.segments,  # type: ignore[arg-type]
    )


_FORMAT_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {"content": {"text/plain": {}, "text/vtt": {}, "application/x-subrip": {}}},
    400: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
}


@router.post(
    "/audio/transcriptions",
    response_model=TranscriptionResponse,
    summary="Transcribe an audio file",
    responses=_FORMAT_RESPONSES,
)
async def create_transcription(
    request: Request,
    file: UploadFile = File(..., description="Audio file: wav, mp3, m4a, ogg, webm, flac, mp4, ..."),
    language: str | None = Form(None, description="ISO-639-1 code (e.g. 'en'). Omit to auto-detect."),
    prompt: str | None = Form(None, description="Optional context: spelling of names, jargon, style."),
    response_format: TranscriptFormat = Form("json"),
    temperature: float | None = Form(None, ge=0.0, le=1.0),
    word_timestamps: bool = Form(False),
    vad_filter: bool | None = Form(None, description="Override the server's VAD setting."),
    model: str | None = Form(None, description="Ignored; accepted for OpenAI SDK compatibility."),
    engine: STTEngine = Depends(get_stt_engine),
) -> Any:
    return await _transcribe_upload(
        request, engine, file, task="transcribe", language=language, prompt=prompt,
        response_format=response_format, temperature=temperature,
        word_timestamps=word_timestamps, vad_filter=vad_filter,
    )


@router.post(
    "/audio/translations",
    response_model=TranscriptionResponse,
    summary="Translate speech into English text",
    responses=_FORMAT_RESPONSES,
)
async def create_translation(
    request: Request,
    file: UploadFile = File(...),
    prompt: str | None = Form(None),
    response_format: TranscriptFormat = Form("json"),
    temperature: float | None = Form(None, ge=0.0, le=1.0),
    model: str | None = Form(None),
    engine: STTEngine = Depends(get_stt_engine),
) -> Any:
    # Note: "turbo" models were not trained for translation; use large-v3 for best results.
    return await _transcribe_upload(
        request, engine, file, task="translate", language=None, prompt=prompt,
        response_format=response_format, temperature=temperature,
        word_timestamps=False, vad_filter=None,
    )


# ------------------------------------------------------------------- WebSocket
def _stream_config(websocket: WebSocket, settings: Settings) -> StreamConfig:
    params = websocket.query_params
    sample_rate = int(params.get("sample_rate", "16000"))
    if not 8000 <= sample_rate <= 48000:
        raise ValueError("sample_rate must be between 8000 and 48000")
    encoding = params.get("encoding", "pcm_s16le")
    if encoding not in ("pcm_s16le", "pcm_f32le"):
        raise ValueError("encoding must be 'pcm_s16le' or 'pcm_f32le'")
    return StreamConfig(
        language=params.get("language") or None,
        input_sample_rate=sample_rate,
        encoding=encoding,  # type: ignore[arg-type]
        partials=params.get("partials", "true").lower() not in ("0", "false", "no"),
        partial_interval_s=settings.stream_partial_interval_ms / 1000,
        endpoint_silence_s=settings.stream_endpoint_silence_ms / 1000,
        max_utterance_s=settings.stream_max_utterance_s,
        vad_threshold=settings.stream_vad_threshold,
        partial_beam_size=settings.stream_partial_beam_size,
        final_beam_size=settings.stt_beam_size,
    )


@ws_router.websocket("/audio/stream-stt")
async def stream_stt(websocket: WebSocket) -> None:
    """Real-time transcription.

    Connect: `wss://host/v1/audio/stream-stt?api_key=KEY&language=en&sample_rate=16000&encoding=pcm_s16le`
    (or send the key in the `X-API-Key` header from native clients).

    Client -> server:
      * binary frames: raw mono PCM in the declared encoding / sample rate (20-250 ms per frame works well)
      * text frames (JSON): `{"type": "flush"}` finalize the current utterance now,
        `{"type": "end"}` finalize and close, `{"type": "config", "language": "es"}` change language.

    Server -> client (JSON):
      `ready`, `partial` {utterance_id, text}, `final` {utterance_id, text, language, start, end},
      `error` {message}, `done` {duration}.
    """
    if await authorize_websocket(websocket) is None:
        return
    settings: Settings = websocket.app.state.settings
    engine: STTEngine | None = websocket.app.state.stt_engine

    await websocket.accept()
    if engine is None:
        await websocket.send_json({"type": "error", "message": "Speech-to-text is disabled on this server."})
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
        return
    try:
        config = _stream_config(websocket, settings)
        await engine.ensure_loaded()
    except ValueError as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        await websocket.close(code=status.WS_1003_UNSUPPORTED_DATA)
        return
    except Exception:
        logger.exception("STT model failed to load")
        await websocket.send_json({"type": "error", "message": "Speech-to-text model is unavailable."})
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
        return

    session = StreamingTranscriber(engine, config)
    control: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    started = last_audio = time.monotonic()

    await websocket.send_json(
        {
            "type": "ready",
            "sample_rate": config.input_sample_rate,
            "encoding": config.encoding,
            "language": config.language,
            "partials": config.partials,
        }
    )

    async def receiver() -> None:
        nonlocal last_audio
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    await control.put(("disconnect", None))
                    return
                data = message.get("bytes")
                if data is not None:
                    if len(data) > _MAX_WS_FRAME_BYTES:
                        await control.put(("error", "Audio frame too large (max 1 MiB)."))
                        continue
                    try:
                        session.add_audio(data)
                        last_audio = time.monotonic()
                    except ValueError as exc:
                        await control.put(("error", str(exc)))
                    continue
                text = message.get("text")
                if text is None:
                    continue
                try:
                    payload = json.loads(text)
                    kind = payload.get("type")
                except (json.JSONDecodeError, AttributeError):
                    await control.put(("error", "Text frames must be JSON objects with a 'type' field."))
                    continue
                if kind == "config":
                    if "language" in payload:
                        config.language = payload["language"] or None
                elif kind in ("flush", "end"):
                    await control.put((kind, None))
                else:
                    await control.put(("error", f"Unknown message type: {kind!r}"))
        except WebSocketDisconnect:
            await control.put(("disconnect", None))

    async def emit(events: list[dict[str, Any]]) -> None:
        for event in events:
            await websocket.send_json(event)

    async def finish(reason: str | None = None) -> None:
        await emit(await session.process(flush=True))
        done: dict[str, Any] = {"type": "done", "duration": session.received_seconds}
        if reason:
            done["reason"] = reason
        await websocket.send_json(done)
        await websocket.close(code=status.WS_1000_NORMAL_CLOSURE)

    receiver_task = asyncio.create_task(receiver())
    try:
        while True:
            try:
                kind, payload = await asyncio.wait_for(control.get(), timeout=_WS_POLL_SECONDS)
            except TimeoutError:
                kind, payload = None, None

            if kind == "disconnect":
                break
            if kind == "error":
                await websocket.send_json({"type": "error", "message": payload})
                continue
            if kind == "flush":
                await emit(await session.process(flush=True))
                continue
            if kind == "end":
                await finish()
                break

            now = time.monotonic()
            if now - started > settings.stream_max_session_s:
                await finish("max_session_duration")
                break
            if now - last_audio > settings.stream_idle_timeout_s:
                await finish("idle_timeout")
                break
            if session.has_pending_audio:
                await emit(await session.process())
    except (WebSocketDisconnect, RuntimeError):
        pass  # client went away mid-send
    except Exception:
        logger.exception("Streaming STT session failed")
        with contextlib.suppress(Exception):
            await websocket.send_json({"type": "error", "message": "Internal error."})
            await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
    finally:
        receiver_task.cancel()
        with contextlib.suppress(BaseException):
            await receiver_task
