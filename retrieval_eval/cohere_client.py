"""What every Cohere SDK call shares: the v2 client, created from COHERE_API_KEY, and the mapping
from SDK errors to the eval's retry rules (http.py). Calls must pass
request_options={"max_retries": 0} so the SDK never retries behind the eval's back."""

import os
from collections.abc import Callable
from typing import Any

import cohere
import httpx
from cohere.core.api_error import ApiError

from retrieval_eval.http import RETRY_STATUSES, ProviderError, TransientError, parse_retry_after

NO_SDK_RETRIES = {"max_retries": 0}


INVALID_TOOL_GENERATION = "INVALID_TOOL_GENERATION"


class InvalidToolGeneration(ProviderError):
    """HTTP 422: the model wrote a tool call the API could not read. The request itself is fine."""


def make_client() -> Any:
    api_key = os.environ.get("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError("COHERE_API_KEY is not set in .env")
    return cohere.ClientV2(api_key=api_key, timeout=60)


def send(call: Callable[[], Any]) -> Any:
    """Runs one SDK call. Retryable failures become TransientError, the rest ProviderError.
    The message uses the status and body only: SDK errors also carry response headers."""
    try:
        return call()
    except ApiError as error:
        detail = f"returned HTTP {error.status_code}: {str(error.body)[:300]}"
        if error.status_code in RETRY_STATUSES:
            raise TransientError(detail, parse_retry_after((error.headers or {}).get("retry-after"))) from None
        invalid = error.status_code == 422 and INVALID_TOOL_GENERATION in str(error.body)
        raise (InvalidToolGeneration if invalid else ProviderError)(f"Cohere {detail}") from None
    except httpx.TransportError as error:
        raise TransientError(type(error).__name__) from None
