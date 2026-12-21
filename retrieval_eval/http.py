"""Retries for provider API calls, shared by raw HTTP (Voyage) and SDK clients (Cohere, with the
SDK's own retries turned off). 429, 5xx and connection failures are retried with exponential
backoff; every other failure (400 bad request, 401 bad key, ...) fails at once. Every request
sent is counted, retries included. Errors never include request headers, so an API key cannot
reach the output."""

import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    pass


class TransientError(Exception):
    """Raised by a request function for a failure worth retrying."""

    def __init__(self, detail: str, retry_after: float | None = None):
        super().__init__(detail)
        self.retry_after = retry_after


@dataclass
class RequestCount:
    """Every request sent, retries included: they count toward provider rate limits."""

    n: int = 0


def parse_retry_after(value: str | None) -> float | None:
    return float(value) if value and value.isdigit() else None


def with_retries[T](
    send: Callable[[], T],
    service: str,
    attempts: int = 5,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] | None = None,
    count: RequestCount | None = None,
) -> T:
    """Calls send() until it returns. It raises TransientError to ask for a retry and anything
    else (normally ProviderError) to fail at once."""
    sleep = sleep or time.sleep  # looked up per call, so tests can patch time.sleep
    for attempt in range(1, attempts + 1):
        if count is not None:
            count.n += 1
        try:
            return send()
        except TransientError as error:
            if attempt == attempts:
                raise ProviderError(f"{service} {error} (gave up after {attempts} attempts)") from None
            sleep(error.retry_after if error.retry_after is not None else base_delay * 2 ** (attempt - 1))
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

    return with_retries(send, service, attempts, base_delay, sleep, count)
