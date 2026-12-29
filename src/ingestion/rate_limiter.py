"""Shared rate limiting, retry with exponential backoff, and env loading utilities."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def load_env_file() -> None:
    """Load environment variables from .env if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        logger.debug("python-dotenv not installed; relying on process environment variables.")


class RateLimiter:
    """Thread-safe token-spacing rate limiter."""

    def __init__(self, calls_per_second: float) -> None:
        if calls_per_second <= 0:
            raise ValueError("calls_per_second must be positive")
        self._min_interval = 1.0 / calls_per_second
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        """Block until the minimum interval since the previous call has elapsed."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_call = time.monotonic()


def retry_with_backoff(
    func: Callable[[], T],
    max_attempts: int = 3,
    backoff_seconds: float = 2.0,
    rate_limiter: RateLimiter | None = None,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    label: str = "operation",
) -> T:
    """Execute a callable with rate limiting and exponential backoff retries."""
    attempt = 1
    while True:
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            return func()
        except retry_on as exc:
            if attempt >= max_attempts:
                raise
            sleep_for = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.1fs...",
                label,
                attempt,
                max_attempts,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)
            attempt += 1


def get_env_var(name: str) -> str | None:
    """Return a non-empty environment variable value or None."""
    val = os.getenv(name)
    if val is None:
        return None
    stripped = val.strip()
    if not stripped or stripped.startswith("your_") or stripped == '"Tu Nombre tu_email@ejemplo.com"':
        return None
    return stripped
