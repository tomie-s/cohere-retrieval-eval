"""CohereReranker and the rerank cache, offline: a fake stands in for cohere.ClientV2."""

import json
from types import SimpleNamespace

import pytest
from cohere.core.api_error import ApiError

from retrieval_eval.cohere_rerank import CohereReranker
from retrieval_eval.http import ProviderError, RateLimiter
from retrieval_eval.rerank_cache import CachedReranker, MissingRerank, RerankCache

DOCS = ["tool a", "tool b", "tool c", "tool d"]


class FakeCohere:
    """Ranks documents in reverse order; fails with the queued status codes first."""

    def __init__(self, failures: tuple[int, ...] = ()):
        self.failures = list(failures)
        self.calls: list[dict] = []

    def rerank(self, **kwargs):
        self.calls.append(kwargs)
        if self.failures:
            raise ApiError(status_code=self.failures.pop(0), body={"message": "nope"}, headers={})
        order = list(range(len(kwargs["documents"])))[::-1][: kwargs["top_n"]]
        results = [SimpleNamespace(index=i, relevance_score=1 - n / 10) for n, i in enumerate(order)]
        return SimpleNamespace(results=results, meta=SimpleNamespace(billed_units=SimpleNamespace(search_units=1.0)))


def _reranker(fake: FakeCohere) -> CohereReranker:
    return CohereReranker("rerank-v3.5", fake, limiter=RateLimiter(10, sleep=lambda _: None))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    delays: list[float] = []
    monkeypatch.setattr("retrieval_eval.http.time.sleep", delays.append)
    return delays


def test_rerank_sends_query_documents_and_top_n_without_sdk_retries():
    fake = FakeCohere()
    result = _reranker(fake).rerank("q", DOCS, top_n=2)
    call = fake.calls[0]
    assert (call["model"], call["query"], call["documents"], call["top_n"]) == ("rerank-v3.5", "q", DOCS, 2)
    assert call["request_options"] == {"max_retries": 0}
    assert [h.index for h in result.hits] == [3, 2]  # positions in the list sent, best first
    assert result.billed_units == {"search_units": 1}
    assert (result.requests, result.retries) == (1, 0)


def test_rerank_retries_429_and_counts_it(no_sleep):
    result = _reranker(FakeCohere(failures=(429,))).rerank("q", DOCS, top_n=2)
    assert (result.requests, result.retries) == (2, 1)
    assert no_sleep == [2.0]


@pytest.mark.parametrize("status", [400, 401])
def test_rerank_does_not_retry_bad_request_or_auth(status):
    fake = FakeCohere(failures=(status,))
    with pytest.raises(ProviderError, match=f"HTTP {status}"):
        _reranker(fake).rerank("q", DOCS, top_n=2)
    assert len(fake.calls) == 1


def test_cached_rerank_reruns_free_and_survives_reload(tmp_path):
    fake = FakeCohere()
    cached = CachedReranker(_reranker(fake), RerankCache("cohere", "rerank-v3.5", tmp_path), allow_paid=True)
    first = cached.rerank("q", DOCS, top_n=2, ids=["a", "b", "c", "d"])
    assert cached.rerank("q", DOCS, top_n=2) == first
    assert len(fake.calls) == 1
    assert (cached.http_requests, cached.billed_units) == (1, {"search_units": 1})

    reloaded = CachedReranker(_reranker(FakeCohere()), RerankCache("cohere", "rerank-v3.5", tmp_path))
    assert reloaded.rerank("q", DOCS, top_n=2) == first  # no API call needed, even without allow_paid
    entry = next(iter(json.loads((tmp_path / "cohere_rerank-v3.5.json").read_text()).values()))
    assert entry["ids"] == ["a", "b", "c", "d"] and entry["top_n"] == 2


@pytest.mark.parametrize("change", [
    {"query": "other"},
    {"documents": DOCS[::-1]},        # same candidates, different order
    {"documents": DOCS[:3]},          # a different N
    {"top_n": 3},
])
def test_rerank_cache_key_covers_query_candidates_and_top_n(tmp_path, change):
    cache = RerankCache("cohere", "rerank-v3.5", tmp_path)
    base = {"query": "q", "documents": DOCS, "top_n": 2}
    assert cache.key(**base) != cache.key(**(base | change))


def test_rerank_cache_key_includes_model(tmp_path):
    a = RerankCache("cohere", "rerank-v3.5", tmp_path)
    b = RerankCache("cohere", "rerank-v4.0-pro", tmp_path)
    assert a.key("q", DOCS, 2) != b.key("q", DOCS, 2) and a.path != b.path


def test_uncached_rerank_needs_allow_paid(tmp_path):
    fake = FakeCohere()
    cached = CachedReranker(_reranker(fake), RerankCache("cohere", "rerank-v3.5", tmp_path))
    with pytest.raises(MissingRerank):
        cached.rerank("q", DOCS, top_n=2)
    assert fake.calls == []


def test_rerank_times_only_the_successful_request(monkeypatch):
    clock = iter([0.0, 10.0, 10.5])  # failed attempt starts; the retry starts and ends
    monkeypatch.setattr("retrieval_eval.cohere_rerank.time.perf_counter", lambda: next(clock))
    result = _reranker(FakeCohere(failures=(429,))).rerank("q", DOCS, top_n=2)
    assert result.seconds == 0.5


def test_cache_entry_without_call_metadata_still_works(tmp_path):
    cache = RerankCache("cohere", "rerank-v3.5", tmp_path)
    old_entry = {"query": "q", "top_n": 2, "documents_sha256": "x", "hits": [{"index": 3, "score": 0.9}, {"index": 2, "score": 0.8}]}
    cache.path.write_text(json.dumps({cache.key("q", DOCS, 2): old_entry}))

    fake = FakeCohere()
    cached = CachedReranker(_reranker(fake), RerankCache("cohere", "rerank-v3.5", tmp_path), allow_paid=True)
    assert [h.index for h in cached.rerank("q", DOCS, top_n=2)] == [3, 2]
    assert cached.cache.original_call("q", DOCS, 2) == {"seconds": None, "billed_units": None}
    assert fake.calls == []
