"""Bounded retries with short backoff and CUDA cache cleanup."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TypeVar

from autodub.gpu import clear_cuda_cache, is_cuda_oom

logger = logging.getLogger(__name__)

T = TypeVar("T")

DEFAULT_ATTEMPTS = 3
DEFAULT_BACKOFF_S = 0.35

# Errors that will fail the same way on every attempt (missing file, no permission, missing
# package, unimplemented path). Retrying them only repeats the failure, and when retries are
# nested (stage retry around an ffmpeg retry) the repeats multiply.
NEVER_RETRY: tuple[type[BaseException], ...] = (
    FileNotFoundError,
    PermissionError,
    IsADirectoryError,
    NotADirectoryError,
    ImportError,
    NotImplementedError,
)


def _is_transient_lock(exc: BaseException) -> bool:
    """A Windows sharing violation (32) or access denied (5) that antivirus or the indexer causes briefly."""
    return isinstance(exc, PermissionError) and getattr(exc, "winerror", None) in (5, 32)


def retry_call(
    fn: Callable[[], T],
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    backoff_s: float = DEFAULT_BACKOFF_S,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    no_retry: tuple[type[BaseException], ...] = NEVER_RETRY,
    label: str = "operation",
    cleanup_cuda: bool = True,
) -> T:
    """Run `fn` up to `attempts` times. GPU errors clear the CUDA cache between tries.

    Exceptions in ``no_retry`` (deterministic by default, see ``NEVER_RETRY``) are raised at once, and
    ``no_retry`` wins over ``retry_on``: a caller that wants to retry one of those types must pass
    ``no_retry=()``. Two kinds of exception are retried anyway: a Windows file lock (``PermissionError``
    with winerror 5 or 32, which usually clears in moments) and nothing else. An exception that carries
    ``retries_exhausted`` (an ffmpeg helper that already retried) is never retried again here, so nested
    retries do not multiply. Exceptions that are raised at once skip the CUDA cache cleanup.
    """
    tries = max(1, int(attempts))
    delay = max(0.0, float(backoff_s))
    last: BaseException | None = None
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below unless it is retryable
            if getattr(exc, "retries_exhausted", False):
                raise
            if isinstance(exc, no_retry) and not _is_transient_lock(exc):
                raise
            if not isinstance(exc, retry_on):
                raise
            last = exc
            gpu_error = is_cuda_oom(exc) or "cuda" in str(exc).lower()
            if cleanup_cuda and gpu_error:
                clear_cuda_cache()
            if attempt + 1 >= tries:
                break
            sleep_for = delay * (attempt + 1)
            logger.warning(
                "%s failed (attempt %s/%s): %s%s",
                label,
                attempt + 1,
                tries,
                exc,
                f"; retrying in {sleep_for:.2f}s" if sleep_for else "; retrying",
            )
            if sleep_for:
                time.sleep(sleep_for)
    assert last is not None
    raise last


def retry_settings(settings: object | None) -> tuple[int, float]:
    attempts = int(getattr(settings, "retry_attempts", DEFAULT_ATTEMPTS) or DEFAULT_ATTEMPTS)
    backoff = float(getattr(settings, "retry_backoff_s", DEFAULT_BACKOFF_S) or 0.0)
    return max(1, attempts), max(0.0, backoff)
