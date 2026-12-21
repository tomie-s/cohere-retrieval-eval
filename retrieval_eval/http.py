"""One POST helper for provider APIs. 429 and 5xx are retried with exponential backoff;
every other failure (400 bad request, 401 bad key, ...) fails at once. Errors never include
request headers, so an API key cannot reach the output."""

import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    pass


@dataclass
class RequestCount:
    """Every HTTP request sent, retries included: they count toward provider rate limits."""

    n: int = 0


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
    sleep = sleep or time.sleep  # looked up per call, so tests can patch time.sleep
    for attempt in range(1, attempts + 1):
        if count is not None:
            count.n += 1
        try:
            response = client.post(url, json=payload, headers=headers)
        except httpx.TransportError as error:
            if attempt == attempts:
                raise ProviderError(f"{service}: {type(error).__name__} after {attempts} attempts") from None
            sleep(base_delay * 2 ** (attempt - 1))
            continue
        if response.is_success:
            return response.json()
        if response.status_code not in RETRY_STATUSES or attempt == attempts:
            detail = response.text[:300].replace("\n", " ")
            raise ProviderError(f"{service} returned HTTP {response.status_code}: {detail}")
        retry_after = response.headers.get("retry-after")
        delay = float(retry_after) if retry_after and retry_after.isdigit() else base_delay * 2 ** (attempt - 1)
        sleep(delay)
    raise AssertionError("unreachable")
