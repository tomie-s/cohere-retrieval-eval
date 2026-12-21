"""Cohere Embed (variants B and D) through the official SDK's v2 client. The SDK's built-in
retries are turned off (max_retries=0) so the eval's own retry rules apply and every request
is counted: see http.py."""

import os
from typing import Any

import cohere
import httpx
from cohere.core.api_error import ApiError

from retrieval_eval.http import RETRY_STATUSES, ProviderError, RequestCount, TransientError, parse_retry_after, with_retries
from retrieval_eval.interfaces import Embeddings, InputType

BATCH_SIZE = 96  # Cohere's maximum texts per embed request
INPUT_TYPES = {"query": "search_query", "document": "search_document"}  # Cohere's asymmetric types


class CohereEmbedder:
    provider = "cohere"

    def __init__(self, model: str, dimension: int, client: Any = None):
        """client: a cohere.ClientV2, or a stand-in with the same embed() in tests. Created from
        COHERE_API_KEY on first use when not given."""
        self.model, self.dimension = model, dimension
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = os.environ.get("COHERE_API_KEY")
            if not api_key:
                raise RuntimeError("COHERE_API_KEY is not set in .env")
            self._client = cohere.ClientV2(api_key=api_key, timeout=60)
        return self._client

    def _embed_batch(self, batch: list[str], input_type: InputType) -> Any:
        try:
            return self._get_client().embed(
                model=self.model,
                input_type=INPUT_TYPES[input_type],
                texts=batch,
                embedding_types=["float"],
                output_dimension=self.dimension,
                truncate="NONE",  # fail on an over-long text rather than embed part of it
                request_options={"max_retries": 0},
            )
        except ApiError as error:
            detail = f"returned HTTP {error.status_code}: {str(error.body)[:300]}"
            if error.status_code in RETRY_STATUSES:
                raise TransientError(detail, parse_retry_after((error.headers or {}).get("retry-after"))) from None
            raise ProviderError(f"Cohere {detail}") from None
        except httpx.TransportError as error:
            raise TransientError(type(error).__name__) from None

    def embed(self, texts: list[str], input_type: InputType) -> Embeddings:
        vectors: list[list[float]] = []
        tokens = 0
        count = RequestCount()
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            response = with_retries(lambda: self._embed_batch(batch, input_type), "Cohere", count=count)
            batch_vectors = response.embeddings.float_ or []
            if len(batch_vectors) != len(batch):
                raise ProviderError(f"Cohere returned {len(batch_vectors)} vectors for {len(batch)} texts")
            vectors += batch_vectors
            billed = response.meta.billed_units if response.meta else None
            tokens += int(billed.input_tokens or 0) if billed else 0
        for vector in vectors:
            if len(vector) != self.dimension:
                raise ProviderError(f"Cohere returned a {len(vector)}-dim vector, expected {self.dimension}")
        return Embeddings(vectors=vectors, billed_units={"input_tokens": tokens}, requests=count.n)
