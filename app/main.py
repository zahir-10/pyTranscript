"""FastAPI application: lifespan model loading, middleware, error format, health check."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import VERSION, Settings, get_settings
from app.rate_limit import RateLimiter
from app.routers import stt, tts
from app.schemas import HealthResponse
from app.services.audio import ffmpeg_available
from app.services.device import device_report
from app.services.stt_engine import STTEngine
from app.services.tts_engine import TTSEngine, create_tts_engine

logger = logging.getLogger("app")

_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    422: "invalid_request_error",
    429: "rate_limit_error",
    503: "service_unavailable",
}


def _error(status_code: int, message: str, details: Any = None, headers: dict[str, str] | None = None) -> JSONResponse:
    body: dict[str, Any] = {"message": message, "type": _ERROR_TYPES.get(status_code, "api_error"), "code": status_code}
    if details is not None:
        body["details"] = details
    return JSONResponse({"error": body}, status_code=status_code, headers=headers)


# ------------------------------------------------------------------- middleware
class RequestContextMiddleware:
    """Adds X-Request-ID / X-Process-Time-Ms (time until headers were sent, i.e. the
    server-side TTFB for streamed audio) and writes one access-log line per request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        request_id = headers.get(b"x-request-id", b"").decode()[:64] or uuid.uuid4().hex
        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                h = MutableHeaders(scope=message)
                h["X-Request-ID"] = request_id
                h["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            logger.info(
                "%s %s %s %.0fms rid=%s",
                scope["method"], scope["path"], status_code, (time.perf_counter() - started) * 1000, request_id,
            )


class BodySizeLimitMiddleware:
    """Reject oversized requests from the Content-Length header before the body is read.
    (Also cap body size at your reverse proxy, which covers chunked uploads.)"""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            for name, value in scope.get("headers") or []:
                if name == b"content-length" and value.isdigit() and int(value) > self.max_bytes:
                    response = _error(413, f"Request body exceeds {self.max_bytes // 2**20} MB.")
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


# ---------------------------------------------------------------------- factory
def create_app(
    settings: Settings | None = None,
    *,
    tts_engine: TTSEngine | None = None,
    stt_engine: STTEngine | None = None,
) -> FastAPI:
    """Build the app. Engines can be injected (tests, custom deployments)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(
            level=settings.log_level.upper(),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        if settings.require_auth and not settings.api_keys:
            raise RuntimeError("API_KEYS is empty. Configure at least one key or set REQUIRE_AUTH=false (dev only).")

        if app.state.tts_engine is None and settings.enable_tts:
            app.state.tts_engine = create_tts_engine(settings)
        if app.state.stt_engine is None and settings.enable_stt:
            app.state.stt_engine = STTEngine(settings)

        preload_tasks: list[asyncio.Task[None]] = []
        if settings.preload_models:
            engines = [e for e in (app.state.tts_engine, app.state.stt_engine) if e is not None]
            if settings.preload_blocking:
                await asyncio.gather(*(e.ensure_loaded() for e in engines))
            else:
                async def _preload(engine: TTSEngine | STTEngine) -> None:
                    try:
                        await engine.ensure_loaded()
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        # Error state and traceback are already recorded/logged by ensure_loaded().
                        pass

                preload_tasks = [asyncio.create_task(_preload(e)) for e in engines]

        app.state.preload_tasks = preload_tasks
        app.state.started_at = time.time()
        logger.info("%s v%s ready", settings.app_name, VERSION)
        yield

        for task in preload_tasks:
            if not task.done():
                task.cancel()
        for task in preload_tasks:
            with contextlib.suppress(BaseException):
                await task

        for engine in (app.state.tts_engine, app.state.stt_engine):
            if engine is not None:
                with contextlib.suppress(Exception):
                    engine.unload()
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    app = FastAPI(
        title=settings.app_name,
        version=VERSION,
        description="Self-hosted speech-to-text and text-to-speech API (faster-whisper + Kokoro).",
        lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.settings = settings
    app.state.tts_engine = tts_engine
    app.state.stt_engine = stt_engine
    app.state.preload_tasks = []
    app.state.rate_limiter = RateLimiter(settings.rate_limit_per_minute, settings.rate_limit_burst)
    app.state.preview_cache = {}
    app.state.ffmpeg_available = ffmpeg_available(settings.ffmpeg_path)
    app.state.started_at = time.time()

    # Order: the last added middleware runs first.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.stt_max_upload_bytes + 2**20)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,  # API keys travel in headers, not cookies
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms", "X-Voice", "X-Sample-Rate", "Retry-After"],
        max_age=600,
    )
    app.add_middleware(RequestContextMiddleware)

    # ----------------------------------------------------------- error handlers
    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, str(exc.detail), headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422, "Request validation failed.", details=jsonable_encoder(exc.errors()))

    @app.exception_handler(Exception)
    async def _unhandled_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error", exc_info=exc)
        return _error(500, "Internal server error.")

    # ------------------------------------------------------------------ routes
    @app.get("/health", response_model=HealthResponse, tags=["System"], summary="Service and model status")
    async def health(request: Request) -> HealthResponse:
        state = request.app.state
        models: dict[str, Any] = {
            "stt": state.stt_engine.info() if state.stt_engine else None,
            "tts": state.tts_engine.info() if state.tts_engine else None,
        }
        active = [m for m in models.values() if m is not None]
        if any(m["status"] == "failed" for m in active):
            overall_status = "degraded"
        elif any(m["status"] == "loading" for m in active) or (
            settings.preload_models and any(not m["loaded"] for m in active)
        ):
            overall_status = "loading"
        else:
            overall_status = "ok"
        return HealthResponse(
            status=overall_status,
            api_status="ok",
            version=VERSION,
            uptime_seconds=round(time.time() - state.started_at, 1),
            ffmpeg_available=state.ffmpeg_available,
            device=await asyncio.to_thread(device_report),
            models=models,
        )

    app.include_router(tts.router)
    app.include_router(stt.router)
    app.include_router(stt.ws_router)
    return app


app = create_app()
