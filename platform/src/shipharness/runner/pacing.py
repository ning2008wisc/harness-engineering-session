"""Thread-safe pacing for hosted inference model calls; never logs credentials or bodies."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any


class GroqCallPacer:
    """Provider-neutral shared pacing for agents and reviewer (legacy class name).

    The lock is only held while reserving a call start; network I/O remains
    concurrent. The next slot is reserved before sleeping, preventing bursts.
    """

    def __init__(
        self,
        interval_s: float = 0.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(interval_s) or interval_s < 0:
            raise ValueError("interval_s must be a finite nonnegative number")
        self.interval_s = interval_s
        self.clock = clock
        self.sleep = sleep
        self._lock = threading.Lock()
        self._next_at = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = self.clock()
            planned = max(now, self._next_at)
            self._next_at = planned + self.interval_s
            delay = max(0.0, planned - now)
        if delay:
            self.sleep(delay)

    def defer(self, seconds: float) -> None:
        """Move the next permitted call forward after a 429."""
        if not math.isfinite(seconds) or seconds <= 0:
            return
        with self._lock:
            self._next_at = max(self._next_at, self.clock() + min(seconds, 300.0))


def retry_after_seconds(exc: BaseException) -> float | None:
    """Parse a numeric Retry-After response header without accessing error bodies.

    Groq 429 responses use seconds. Unexpected values fall back to backoff.
    """
    response: Any = getattr(exc, "response", None)
    headers: Any = getattr(response, "headers", None)
    raw: Any = headers.get("retry-after") if headers is not None else None
    try:
        seconds = float(raw)
    except (ValueError, TypeError):
        return None
    return min(seconds, 300.0) if math.isfinite(seconds) and seconds > 0 else None
