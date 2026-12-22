"""Cohere Rerank (variants C and D) through the official SDK's v2 client, paced to the trial
key's limit and with the SDK's own retries turned off (see http.py and cohere_client.py)."""

import time
from typing import Any

from retrieval_eval import cohere_client
from retrieval_eval.http import ProviderError, RateLimiter, RequestCount, with_retries
from retrieval_eval.interfaces import Reranked, RerankHit

TRIAL_RERANKS_PER_MINUTE = 10  # Cohere trial key limit, from the key-and-limits task (Task 1, CBO-1)


class CohereReranker:
    provider = "cohere"

    def __init__(self, model: str, client: Any = None, limiter: RateLimiter | None = None):
        """client: a cohere.ClientV2, or a stand-in with the same rerank() in tests. Created
        from COHERE_API_KEY on first use when not given."""
        self.model = model
        self._client = client
        self.limiter = limiter or RateLimiter(TRIAL_RERANKS_PER_MINUTE)

    def _rerank(self, query: str, documents: list[str], top_n: int) -> tuple[Any, float]:
        """The response and how long this one request took."""
        if self._client is None:
            self._client = cohere_client.make_client()
        client = self._client
        start = time.perf_counter()
        response = cohere_client.send(lambda: client.rerank(
            model=self.model,
            query=query,
            documents=documents,
            top_n=top_n,
            request_options=cohere_client.NO_SDK_RETRIES,
        ))
        return response, time.perf_counter() - start

    def rerank(self, query: str, documents: list[str], top_n: int) -> Reranked:
        count = RequestCount()
        response, seconds = with_retries(lambda: self._rerank(query, documents, top_n), "Cohere", count=count,
                                         limiter=self.limiter)
        hits = [RerankHit(index=r.index, score=r.relevance_score) for r in response.results]
        if len(hits) != min(top_n, len(documents)) or not all(0 <= h.index < len(documents) for h in hits):
            raise ProviderError(f"Cohere returned {len(hits)} rerank results for top_n={top_n} of {len(documents)}")
        billed = response.meta.billed_units if response.meta else None
        units = int(billed.search_units or 0) if billed else 0
        return Reranked(hits=hits, billed_units={"search_units": units}, requests=count.n, retries=count.retries,
                        seconds=seconds)
