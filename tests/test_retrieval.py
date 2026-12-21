"""Variant A parity and the retrieval building blocks. All offline: the parity run uses the
engine's pinned vectors only and fails if it would need an API call."""

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from retrieval_eval.config import CONFIGS_DIR, RetrievalConfig, Search, load_config
from retrieval_eval.embedding_cache import CachedEmbedder, EmbeddingCache, MissingEmbedding
from retrieval_eval.http import ProviderError, post_json
from retrieval_eval.interfaces import Embeddings
from retrieval_eval.manifest import prompt_hash
from retrieval_eval.metrics import relevance
from retrieval_eval.retrieve import Hit, search
from retrieval_eval.runner import run, uses_engine_tool_vectors
from retrieval_eval.tool_text import TEMPLATES
from retrieval_eval.voyage import VoyageEmbedder

DATA = Path(__file__).resolve().parents[1] / "data"
ENGINE_RUN = json.loads((DATA / "engine_v1.0" / "completion-run1.json").read_text())["cases"]["retrieval"]


@pytest.fixture(scope="module")
def parity(tmp_path_factory):
    path = CONFIGS_DIR / "a_engine_parity.yaml"
    config = load_config(path)
    assert isinstance(config, RetrievalConfig)
    run_dir, summary = run(config, path, allow_paid=False, runs_dir=tmp_path_factory.mktemp("runs"))
    results = {r["id"]: r for r in map(json.loads, (run_dir / "results.jsonl").read_text().splitlines())}
    return summary, results


def test_parity_reproduces_engine_hit_at_5(parity):
    summary, _ = parity
    assert summary["hit@5"] == {"count": 25, "of": 28, "rate": 0.893}
    assert summary["misses@5"] == ["sav-02", "debt-04", "edge-06"]
    assert summary["no_match"] == {"passed": 2, "of": 2}
    assert summary["usage"]["embed_http_requests"] == 0


def test_parity_matches_engine_case_by_case(parity):
    _, results = parity
    assert results.keys() == ENGINE_RUN.keys()
    for case_id, engine in ENGINE_RUN.items():
        ours = results[case_id]
        assert [(r["name"], r["similarity"]) for r in ours["returned"]] == [
            (r["name"], r["similarity"]) for r in engine["returned"]], case_id
        for key in ("mrr", "recall", "category_precision", "forbidden_returned", "missing_categories"):
            if key in engine:
                assert ours["scores"][key] == pytest.approx(engine[key]), (case_id, key)


def _hit(i, sim, canadian=True):
    return Hit(f"t{i}", f"Tool {i}", sim, canadian)


def test_search_applies_threshold_then_top_k_then_canada_filter():
    ranked = [_hit(1, 0.9, canadian=False), _hit(2, 0.8), _hit(3, 0.5), _hit(4, 0.4)]
    assert [h.id for h in search(ranked, Search(top_k=2, threshold=None, canada_filter=True))] == ["t2"]
    assert [h.id for h in search(ranked, Search(top_k=5, threshold=0.45, canada_filter=False))] == ["t1", "t2", "t3"]
    only_foreign = [_hit(1, 0.9, canadian=False)]
    assert search(only_foreign, Search(top_k=5, threshold=None, canada_filter=True)) == only_foreign


def test_hit_at_k_and_mrr():
    case = {"ideal": [{"id": "b"}], "forbidden": [], "categories": [], "required_categories": [],
            "forbidden_categories": []}
    catalogue = {i: {"category": []} for i in "abc"}
    scores = relevance(case, ["a", "c", "b"], catalogue)
    assert (scores["hit@1"], scores["hit@3"], scores["hit@5"]) == (False, True, True)
    assert scores["mrr"] == pytest.approx(1 / 3)


def test_prompt_hash_changes_when_template_source_changes(monkeypatch):
    config = load_config(CONFIGS_DIR / "a_baseline.yaml")
    before = prompt_hash(config)["sha256"]

    def edited(tool: dict) -> str:
        return tool["name"]

    monkeypatch.setitem(TEMPLATES, "engine-v1.0-buildToolText", edited)
    assert prompt_hash(config)["sha256"] != before


class FakeEmbedder:
    provider, model, dimension = "fake", "fake-1", 2

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts, input_type):
        self.calls.append(texts)
        return Embeddings([[1.0, float(len(t))] for t in texts], {"input_tokens": len(texts)})


def test_cached_embedder_calls_only_for_missing_texts(tmp_path):
    fake = FakeEmbedder()
    cache = EmbeddingCache("fake", "fake-1", 2, cache_dir=tmp_path)
    with pytest.raises(MissingEmbedding):
        CachedEmbedder(fake, cache).embed(["a"], "query")

    embedder = CachedEmbedder(fake, cache, allow_paid=True)
    embedder.embed(["a", "bb"], "query")
    embedder.embed(["a", "bb", "ccc"], "query")
    assert fake.calls == [["a", "bb"], ["ccc"]]
    assert embedder.billed_units == {"input_tokens": 3}
    # Same text as a document is a different cache entry; reloaded caches keep entries.
    reloaded = EmbeddingCache("fake", "fake-1", 2, cache_dir=tmp_path)
    assert reloaded.get("a", "query") == [1.0, 1.0]
    assert reloaded.get("a", "document") is None


def test_cache_key_includes_model_and_dimension(tmp_path):
    a = EmbeddingCache("cohere", "embed-v4.0", 1536, cache_dir=tmp_path)
    b = EmbeddingCache("cohere", "embed-v4.0", 512, cache_dir=tmp_path)
    assert a.key("x", "query") != b.key("x", "query")
    assert a.path != b.path


def _client(statuses):
    responses = iter(statuses)

    def handler(request):
        status = next(responses)
        return httpx.Response(status, json={"ok": True} if status == 200 else {"error": "x"})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_post_retries_429_and_5xx_with_backoff():
    delays = []
    body = post_json(_client([429, 503, 200]), "https://x", {}, {}, "Test", sleep=delays.append)
    assert body == {"ok": True}
    assert delays == [2.0, 4.0]


@pytest.mark.parametrize("status", [400, 401])
def test_post_does_not_retry_bad_request_or_auth(status):
    delays = []
    with pytest.raises(ProviderError, match=str(status)):
        post_json(_client([status, 200]), "https://x", {}, {"Authorization": "Bearer secret"}, "Test",
                  sleep=delays.append)
    assert delays == []


def test_reranker_config_is_rejected_before_any_run_folder(tmp_path):
    path = CONFIGS_DIR / "c_voyage_rerank.yaml"
    config = load_config(path)
    assert isinstance(config, RetrievalConfig)
    with pytest.raises(NotImplementedError, match="reranking"):
        run(config, path, runs_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_pinned_tool_vectors_only_while_template_and_catalogue_match(monkeypatch, tmp_path):
    config = load_config(CONFIGS_DIR / "a_baseline.yaml")
    assert isinstance(config, RetrievalConfig)
    assert uses_engine_tool_vectors(config)

    def edited(tool: dict) -> str:
        return tool["name"]

    with monkeypatch.context() as m:
        m.setitem(TEMPLATES, "engine-v1.0-buildToolText", edited)
        assert not uses_engine_tool_vectors(config)

    changed = tmp_path / "catalogue.jsonl"
    changed.write_text(config.dataset.catalogue.read_text().replace("Scotiabank StartRight", "StartRight", 1))
    assert not uses_engine_tool_vectors(replace(config, dataset=replace(config.dataset, catalogue=changed)))


def test_voyage_counts_every_http_request(monkeypatch):
    statuses = iter([429, 200, 200])

    def handler(request):
        status = next(statuses)
        if status != 200:
            return httpx.Response(status, json={"error": "rate limited"})
        n = len(json.loads(request.content)["input"])
        data = [{"index": i, "embedding": [0.0] * 512} for i in range(n)]
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": n}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = VoyageEmbedder("voyage-3-lite", 512, client, api_key="test")
    delays = []
    monkeypatch.setattr("retrieval_eval.http.time.sleep", delays.append)
    result = embedder.embed([f"t{i}" for i in range(129)], "document")
    assert delays == [2.0]
    assert len(result.vectors) == 129
    assert result.requests == 3  # two batches (128 + 1), one of them retried after a 429
    assert result.billed_units == {"input_tokens": 129}
