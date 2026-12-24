"""In-process token-bucket rate limiter.

State lives in memory, so limits apply per process. Run one worker per container
(the models are per-process anyway) or move the buckets to Redis when scaling out
behind a load balancer that does not use sticky routing.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: float


class RateLimiter:
    _MAX_KEYS = 50_000

    def __init__(self, per_minute: int, burst: int = 0) -> None:
        self.enabled = per_minute > 0
        self.limit = per_minute
        self.capacity = float(burst or per_minute)
        self.refill_per_second = per_minute / 60.0
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, cost: float = 1.0) -> RateLimitResult:
        if not self.enabled:
            return RateLimitResult(True, 0, 0, 0.0)

        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_second)
            if tokens >= cost:
                tokens -= cost
                allowed, retry_after = True, 0.0
            else:
                allowed = False
                retry_after = (cost - tokens) / self.refill_per_second
            self._buckets[key] = (tokens, now)
            if len(self._buckets) > self._MAX_KEYS:
                self._prune(now)
        return RateLimitResult(allowed, self.limit, int(tokens), retry_after)

    def _prune(self, now: float) -> None:
        """Drop buckets that have fully refilled; they carry no state."""
        full = [
            key
            for key, (tokens, last) in self._buckets.items()
            if tokens + (now - last) * self.refill_per_second >= self.capacity
        ]
        for key in full:
            del self._buckets[key]
