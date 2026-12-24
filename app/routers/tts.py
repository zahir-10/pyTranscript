"""Text-to-speech endpoints."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response, StreamingResponse

from app.auth import authorize
from app.config import Settings
from app.schemas import AudioFormat, ErrorResponse, SpeechRequest, VoiceInfo, VoicesResponse
from app.services.audio import FFMPEG_FORMATS, MEDIA_TYPES, encode_audio_stream, wav_header
from app.services.tts_engine import TTSEngine, UnknownVoiceError

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/v1",
    tags=["Text to Speech"],
    dependencies=[Depends(authorize)],
    responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}},
)

_PREVIEW_CACHE_SIZE = 256


async def get_tts_engine(request: Request) -> TTSEngine:
    engine: TTSEngine | None = request.app.state.tts_engine
    if engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Text-to-speech is disabled on this server.")
    try:
        await engine.ensure_loaded()
    except Exception as exc:
        logger.exception("TTS model failed to load")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Text-to-speech model is unavailable.") from exc
    return engine


def _check_format(request: Request, fmt: str) -> None:
    if fmt in FFMPEG_FORMATS and not request.app.state.ffmpeg_available:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Format '{fmt}' requires ffmpeg, which is not installed on this server. Use 'wav' or 'pcm'.",
        )


def _encode(engine: TTSEngine, settings: Settings, text: str, voice: str, speed: float, fmt: str) -> AsyncIterator[bytes]:
    return encode_audio_stream(
        engine.stream_pcm16(text, voice, speed),
        fmt,
        engine.sample_rate,
        ffmpeg_path=settings.ffmpeg_path,
        bitrate=settings.mp3_bitrate,
    )


@router.get("/voices", response_model=VoicesResponse, summary="List available voices")
async def list_voices(engine: TTSEngine = Depends(get_tts_engine)) -> VoicesResponse:
    default = engine.resolve_voice(None)
    voices = [
        VoiceInfo(
            id=v.id,
            name=v.name,
            gender=v.gender,  # type: ignore[arg-type]
            accent=v.accent,
            language=v.language,
            engine=v.engine,
            sample_rate=engine.sample_rate,
            preview_text=v.preview_text,
            preview_url=f"/v1/voices/{v.id}/preview",
            aliases=engine.aliases_for(v.id),
            is_default=v.id == default,
        )
        for v in engine.list_voices()
    ]
    return VoicesResponse(engine=engine.name, default_voice=default, voices=voices)


@router.get(
    "/voices/{voice_id}/preview",
    summary="Audio sample for a voice",
    response_class=Response,
    responses={200: {"content": {mt: {} for mt in MEDIA_TYPES.values()}}, 404: {"model": ErrorResponse}},
)
async def preview_voice(
    voice_id: str,
    request: Request,
    fmt: AudioFormat = Query("mp3", alias="format"),
    engine: TTSEngine = Depends(get_tts_engine),
) -> Response:
    try:
        voice_id = engine.resolve_voice(voice_id)
    except UnknownVoiceError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    _check_format(request, fmt)

    cache: dict[tuple[str, str, str], bytes] = request.app.state.preview_cache
    key = (engine.name, voice_id, fmt)
    data = cache.get(key)
    if data is None:
        voice = engine.get_voice(voice_id)
        assert voice is not None
        settings: Settings = request.app.state.settings
        if fmt == "wav":  # finite file: write real sizes in the header
            pcm = b"".join([c async for c in engine.stream_pcm16(voice.preview_text, voice_id)])
            data = wav_header(engine.sample_rate, len(pcm)) + pcm
        else:
            data = b"".join([c async for c in _encode(engine, settings, voice.preview_text, voice_id, 1.0, fmt)])
        if len(cache) >= _PREVIEW_CACHE_SIZE:
            cache.pop(next(iter(cache)))
        cache[key] = data

    return Response(
        content=data,
        media_type=MEDIA_TYPES[fmt],
        headers={"Cache-Control": "private, max-age=86400", "X-Voice": voice_id},
    )


@router.post(
    "/audio/speech",
    summary="Synthesize speech (streaming)",
    response_class=StreamingResponse,
    responses={
        200: {"content": {mt: {} for mt in MEDIA_TYPES.values()}, "description": "Audio stream"},
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
    },
)
async def create_speech(
    body: SpeechRequest, request: Request, engine: TTSEngine = Depends(get_tts_engine)
) -> StreamingResponse:
    """Stream synthesized audio as it is generated, sentence by sentence.

    `pcm` is raw signed 16-bit little-endian mono at the voice's sample rate
    (see the `X-Sample-Rate` header): the lowest-latency choice for real-time playback.
    """
    settings: Settings = request.app.state.settings
    text = body.text.strip()
    if not text:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "`text` must not be empty.")
    if len(text) > settings.tts_max_chars:
        raise HTTPException(
            413,
            f"`text` is {len(text)} characters; the maximum is {settings.tts_max_chars}.",
        )
    try:
        voice = engine.resolve_voice(body.voice)
    except UnknownVoiceError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    _check_format(request, body.format)

    stream = _encode(engine, settings, text, voice, body.speed, body.format)

    # Pull the first chunk before sending headers so that synthesis failures become a
    # proper 500 instead of a truncated 200. This adds no latency: the client could not
    # receive anything sooner anyway.
    try:
        first = await anext(stream)
    except StopAsyncIteration:
        first = b""
    except Exception as exc:
        await stream.aclose()
        logger.exception("Speech synthesis failed")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Speech synthesis failed.") from exc

    async def body_iter() -> AsyncIterator[bytes]:
        try:
            if first:
                yield first
            async for chunk in stream:
                yield chunk
        except Exception:
            logger.exception("Speech stream aborted mid-response")
            raise
        finally:
            await stream.aclose()

    return StreamingResponse(
        body_iter(),
        media_type=MEDIA_TYPES[body.format],
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": f'inline; filename="speech.{body.format}"',
            "X-Voice": voice,
            "X-Sample-Rate": str(engine.sample_rate),
            "X-Accel-Buffering": "no",  # disable nginx proxy buffering for streaming
        },
    )
