"""CohereEmbedder and the tool-embedding step, offline: a fake stands in for cohere.ClientV2."""

import json
from types import SimpleNamespace

import pytest
from cohere.core.api_error import ApiError

from retrieval_eval.cohere_embed import CohereEmbedder
from retrieval_eval.config import CONFIGS_DIR, RetrievalConfig, load_config
from retrieval_eval.embedding_cache import CachedEmbedder, EmbeddingCache
from retrieval_eval.http import ProviderError
from retrieval_eval.runner import embed_tools


class FakeCohere:
    """Records each embed() call; fails with the queued status codes first."""

    def __init__(self, dimension: int = 1536, failures: tuple[int, ...] = (), wrong_dimension: bool = False):
        self.dimension, self.failures, self.wrong_dimension = dimension, list(failures), wrong_dimension
        self.calls: list[dict] = []

    def embed(self, **kwargs):
        self.calls.append(kwargs)
        if self.failures:
            raise ApiError(status_code=self.failures.pop(0), body={"message": "nope"}, headers={})
        size = self.dimension - 1 if self.wrong_dimension else self.dimension
        texts = kwargs["texts"]
        return SimpleNamespace(
            embeddings=SimpleNamespace(float_=[[float(len(t))] * size for t in texts]),
            meta=SimpleNamespace(billed_units=SimpleNamespace(input_tokens=float(10 * len(texts)))),
        )


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    delays: list[float] = []
    monkeypatch.setattr("retrieval_eval.http.time.sleep", delays.append)
    return delays


def test_batches_of_96_with_document_input_type_and_no_truncation():
    fake = FakeCohere()
    result = CohereEmbedder("embed-v4.0", 1536, fake).embed([f"tool {i}" for i in range(205)], "document")
    assert [len(c["texts"]) for c in fake.calls] == [96, 96, 13]
    call = fake.calls[0]
    assert (call["model"], call["input_type"], call["embedding_types"]) == ("embed-v4.0", "search_document", ["float"])
    assert (call["output_dimension"], call["truncate"]) == (1536, "NONE")
    assert call["request_options"] == {"max_retries": 0}  # the SDK must not retry behind our back
    assert len(result.vectors) == 205 and {len(v) for v in result.vectors} == {1536}
    assert result.requests == 3
    assert result.billed_units == {"input_tokens": 2050}


def test_queries_use_search_query():
    fake = FakeCohere()
    CohereEmbedder("embed-v4.0", 1536, fake).embed(["q"], "query")
    assert fake.calls[0]["input_type"] == "search_query"


def test_retries_429_and_counts_it(no_sleep):
    fake = FakeCohere(failures=(429, 503))
    result = CohereEmbedder("embed-v4.0", 1536, fake).embed(["a"], "document")
    assert result.requests == 3
    assert no_sleep == [2.0, 4.0]


@pytest.mark.parametrize("status", [400, 401])
def test_does_not_retry_bad_request_or_auth(status, no_sleep):
    fake = FakeCohere(failures=(status,))
    with pytest.raises(ProviderError, match=f"HTTP {status}"):
        CohereEmbedder("embed-v4.0", 1536, fake).embed(["a"], "document")
    assert len(fake.calls) == 1 and no_sleep == []


def test_rejects_wrong_dimension():
    with pytest.raises(ProviderError, match="1535-dim"):
        CohereEmbedder("embed-v4.0", 1536, FakeCohere(wrong_dimension=True)).embed(["a"], "document")


def test_embed_tools_caches_all_205_and_reruns_free(tmp_path):
    path = CONFIGS_DIR / "b_cohere_embed.yaml"
    config = load_config(path)
    assert isinstance(config, RetrievalConfig)

    def embedder(fake: FakeCohere) -> CachedEmbedder:
        cache = EmbeddingCache("cohere", "embed-v4.0", 1536, cache_dir=tmp_path / "cache")
        return CachedEmbedder(CohereEmbedder("embed-v4.0", 1536, fake), cache, allow_paid=True)

    first = FakeCohere()
    run_dir, summary = embed_tools(config, path, runs_dir=tmp_path / "runs", embedder=embedder(first))
    assert run_dir.name.endswith("_b_cohere_embed_embed-tools")
    assert (run_dir / "manifest.json").exists()
    assert (summary["tools"], summary["dimension"]) == (205, 1536)
    assert summary["usage"]["embed_http_requests"] == 3

    cached = json.loads((tmp_path / "cache" / "cohere_embed-v4.0_1536.json").read_text())
    assert len(cached) == 205
    assert all(e["input_type"] == "document" and e["id"] for e in cached.values())

    second = FakeCohere()
    _, summary = embed_tools(config, path, runs_dir=tmp_path / "runs2", embedder=embedder(second))
    assert second.calls == [] and summary["usage"]["embed_http_requests"] == 0


def test_saving_keeps_what_another_run_cached_meanwhile(tmp_path):
    mine, other = (EmbeddingCache("cohere", "m", 1, tmp_path) for _ in range(2))
    mine.put("a", "query", [1.0])
    other.put("b", "query", [2.0])
    mine.save()
    other.save()
    saved = EmbeddingCache("cohere", "m", 1, tmp_path)
    assert (saved.get("a", "query"), saved.get("b", "query")) == ([1.0], [2.0])
    assert [p.name for p in tmp_path.iterdir()] == ["cohere_m_1.json"]
