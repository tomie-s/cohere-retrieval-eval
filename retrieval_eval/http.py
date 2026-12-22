"""Retries and pacing for provider API calls, shared by raw HTTP (Voyage) and SDK clients
(Cohere, with the SDK's own retries turned off).

- 429, 5xx and connection failures are retried with exponential backoff plus random jitter;
  a retry-after hint (in seconds) is honoured exactly. Every other failure (400 bad request,
  401 bad key, ...) fails at once: it will not fix itself.
- Every retry is logged as a warning, and every request sent is counted, retries included.
- RateLimiter spaces requests to stay under a per-minute limit (the trial key allows 10
  reranks a minute).
- Errors never include request headers, so an API key cannot reach the output.
"""

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504}

log = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    pass


class TransientError(Exception):
    """Raised by a request function for a failure worth retrying."""

    def __init__(self, detail: str, retry_after: float | None = None):
        super().__init__(detail)
        self.retry_after = retry_after


@dataclass
class RequestCount:
    """Requests sent, retries included (they count toward provider rate limits), how many of
    them were retries, and the time spent in the successful ones (no pacing or backoff waits)."""

    n: int = 0
    retries: int = 0
    seconds: float = 0.0


def parse_retry_after(value: str | None) -> float | None:
    """Seconds only. The HTTP-date form is ignored, so the usual backoff applies instead."""
    return float(value) if value and value.isdigit() else None


def jitter(delay: float) -> float:
    """±20%, so clients that failed together do not all retry at the same moment."""
    return delay * random.uniform(0.8, 1.2)


class RateLimiter:
    """Keeps at least 60 / per_minute seconds between the starts of consecutive requests."""

    def __init__(
        self,
        per_minute: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] | None = None,
    ):
        self.interval = 60 / per_minute
        self.clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self._last + self.interval - self.clock()
            if remaining > 0:
                (self._sleep or time.sleep)(remaining)
        self._last = self.clock()


def with_retries[T](
    send: Callable[[], T],
    service: str,
    attempts: int = 5,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] | None = None,
    count: RequestCount | None = None,
    limiter: RateLimiter | None = None,
    spread: Callable[[float], float] | None = None,
) -> T:
    """Calls send() until it returns. It raises TransientError to ask for a retry and anything
    else (normally ProviderError) to fail at once. The limiter, if given, paces every attempt."""
    sleep = sleep or time.sleep  # both looked up per call, so tests can patch them
    spread = spread or jitter
    for attempt in range(1, attempts + 1):
        if limiter is not None:
            limiter.wait()
        if count is not None:
            count.n += 1
            count.retries += attempt > 1
        start = time.perf_counter()
        try:
            result = send()
            if count is not None:
                count.seconds += time.perf_counter() - start
            return result
        except TransientError as error:
            if attempt == attempts:
                raise ProviderError(f"{service} {error} (gave up after {attempts} attempts)") from None
            if error.retry_after is not None:
                delay = error.retry_after
            else:
                delay = spread(base_delay * 2 ** (attempt - 1))
            log.warning("%s %s: retry %d of %d in %.1fs", service, error, attempt, attempts - 1, delay)
            sleep(delay)
    raise AssertionError("unreachable")


def post_json(
    client: httpx.Client,
    url: str,
    payload: dict,
    headers: dict[str, str],
    service: str,
    attempts: int = 5,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] | None = None,
    count: RequestCount | None = None,
    spread: Callable[[float], float] | None = None,
) -> dict:
    def send() -> dict:
        try:
            response = client.post(url, json=payload, headers=headers)
        except httpx.TransportError as error:
            raise TransientError(type(error).__name__) from None
        if response.is_success:
            return response.json()
        detail = f"returned HTTP {response.status_code}: {response.text[:300].replace(chr(10), ' ')}"
        if response.status_code in RETRY_STATUSES:
            raise TransientError(detail, parse_retry_after(response.headers.get("retry-after")))
        raise ProviderError(f"{service} {detail}")

    return with_retries(send, service, attempts, base_delay, sleep, count, spread=spread)
