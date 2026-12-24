"""Bridge blocking model generators into async streams without blocking the event loop."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Literal, TypeVar

logger = logging.getLogger(__name__)

ModelStatus = Literal["unloaded", "loading", "ready", "failed"]

_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/(?:Users|home|root|var|tmp|opt|etc|usr|app|models)/)\S+")
_URL_CREDS_RE = re.compile(r"(https?://)[^/@\s]+@")
_SECRET_RE = re.compile(r"(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]{6,}|api[_-]?key[=:]\S+)", re.IGNORECASE)


def sanitize_error(exc: BaseException, max_len: int = 240) -> str:
    """Format an exception message safely for /health without exposing paths or secrets."""
    msg = f"{type(exc).__name__}: {exc}".strip()
    msg = _URL_CREDS_RE.sub(r"\1***@", msg)
    msg = _SECRET_RE.sub("[redacted]", msg)
    msg = _PATH_RE.sub("<path>", msg)
    msg = " ".join(msg.split())
    if len(msg) > max_len:
        msg = msg[: max_len - 3] + "..."
    return msg


class ModelLifecycleMixin:
    """Shared single-flight async loading, status tracking, and error recording."""

    _load_lock: asyncio.Lock
    _status: ModelStatus
    _load_error: str | None
    load_seconds: float | None

    def _init_lifecycle(self) -> None:
        self._load_lock = asyncio.Lock()
        self._status: ModelStatus = "unloaded"
        self._load_error: str | None = None
        self.load_seconds: float | None = None

    @property
    def loaded(self) -> bool:
        raise NotImplementedError

    @property
    def status(self) -> ModelStatus:
        if self.loaded:
            return "ready"
        return self._status

    @property
    def load_error(self) -> str | None:
        return None if self.loaded else self._load_error

    def load(self) -> None:
        raise NotImplementedError

    def _reset_lifecycle(self) -> None:
        self._status = "unloaded"
        self._load_error = None
        self.load_seconds = None

    async def ensure_loaded(self) -> None:
        """Load the model at most once across concurrent callers."""
        if self.loaded:
            return
        async with self._load_lock:
            if self.loaded:
                return
            if self._status == "failed":
                raise RuntimeError(self._load_error or "Model initialization failed.")
            self._status = "loading"
            self._load_error = None
            started = time.perf_counter()
            try:
                await asyncio.to_thread(self.load)
            except asyncio.CancelledError:
                if not self.loaded:
                    self._status = "unloaded"
                raise
            except Exception as exc:
                self._status = "failed"
                self._load_error = sanitize_error(exc)
                logger.exception("Model %s initialization failed", getattr(self, "name", type(self).__name__))
                raise
            if not self.loaded:
                err = RuntimeError("Model load completed without marking engine as loaded.")
                self._status = "failed"
                self._load_error = sanitize_error(err)
                raise err
            self._status = "ready"
            self.load_seconds = round(time.perf_counter() - started, 2)

T = TypeVar("T")

_ITEM, _DONE, _ERROR = 0, 1, 2


async def iterate_in_thread(
    factory: Callable[[threading.Event], Iterator[T]], *, max_buffer: int = 4
) -> AsyncIterator[T]:
    """Run a blocking generator in a worker thread and yield its items asynchronously.

    `factory` receives a `threading.Event` that is set when the consumer goes away
    (e.g. the HTTP client disconnected); generators should check it between chunks.
    The bounded queue applies backpressure so generation never runs far ahead of a
    slow client. When the async iterator is closed, this waits for the thread to stop,
    so callers holding a GPU semaphore release it only after inference has ended.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[int, object]] = asyncio.Queue(maxsize=max_buffer)
    cancel = threading.Event()

    def put(message: tuple[int, object]) -> bool:
        try:
            future = asyncio.run_coroutine_threadsafe(queue.put(message), loop)
        except RuntimeError:  # event loop closed
            return False
        while True:
            try:
                future.result(timeout=0.1)
                return True
            except TimeoutError:
                if cancel.is_set():
                    future.cancel()
                    return False

    def worker() -> None:
        try:
            for item in factory(cancel):
                if cancel.is_set() or not put((_ITEM, item)):
                    return
            put((_DONE, None))
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            put((_ERROR, exc))

    thread_done = loop.run_in_executor(None, worker)
    try:
        while True:
            kind, value = await queue.get()
            if kind == _DONE:
                return
            if kind == _ERROR:
                raise value  # type: ignore[misc]
            yield value  # type: ignore[misc]
    finally:
        cancel.set()
        try:
            await thread_done
        except Exception:
            pass
