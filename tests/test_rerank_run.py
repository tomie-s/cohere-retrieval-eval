"""Variant C through the runner, offline: pinned Voyage vectors for the engine's queries, and a
fake reranker that reverses its candidates."""

import json
from dataclasses import replace

import pytest

from retrieval_eval.config import CONFIGS_DIR, RetrievalConfig, Search, load_config
from retrieval_eval.interfaces import Reranked, RerankHit
from retrieval_eval.rerank_cache import CachedReranker, MissingRerank, RerankCache
from retrieval_eval.retrieve import Hit
from retrieval_eval.runner import candidate_recall, load_catalogue, rerank_search, run
from retrieval_eval.tool_text import TEMPLATES

PATH = CONFIGS_DIR / "c_voyage_rerank.yaml"


class ReversingReranker:
    provider, model = "cohere", "rerank-v3.5"

    def __init__(self):
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(self, query, documents, top_n):
        self.calls.append((query, documents, top_n))
        order = list(range(len(documents)))[::-1][:top_n]
        hits = [RerankHit(i, 1 - n / 10) for n, i in enumerate(order)]
        return Reranked(hits, {"search_units": 1}, seconds=0.25)


@pytest.fixture
def config() -> RetrievalConfig:
    """Variant C on the engine's cases, whose query vectors are pinned in data/."""
    c, parity = load_config(PATH), load_config(CONFIGS_DIR / "a_engine_parity.yaml")
    assert isinstance(c, RetrievalConfig) and isinstance(parity, RetrievalConfig)
    return replace(c, dataset=parity.dataset)


def _cached(fake, tmp_path, allow_paid=True) -> CachedReranker:
    return CachedReranker(fake, RerankCache("cohere", "rerank-v3.5", tmp_path / "cache"), allow_paid)


def _results(run_dir) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]


def _ranked(config, n, foreign=()):
    """The first n catalogue tools in id order, those at the given ranks marked non-Canadian."""
    catalogue = load_catalogue(config.dataset.catalogue)
    ids = sorted(catalogue)[:n]
    return catalogue, [Hit(t, catalogue[t]["name"], 1 - i / 100, i not in foreign) for i, t in enumerate(ids, 1)]


def test_rerank_sends_embedded_text_and_maps_positions_to_tools(config, tmp_path):
    fake = ReversingReranker()
    catalogue, ranked = _ranked(config, 30)
    rows, trace = rerank_search(config, "prefix: q", ranked, catalogue, _cached(fake, tmp_path))
    template = TEMPLATES[config.document_template]
    assert fake.calls == [("prefix: q", [template(catalogue[h.id]) for h in ranked[:20]], 5)]
    assert [r["id"] for r in rows] == [h.id for h in ranked[15:20]][::-1]
    assert [r["embedding_rank"] for r in rows] == [20, 19, 18, 17, 16]
    assert rows[0]["rerank_score"] == 1.0
    assert trace == {
        "candidates": [h.id for h in ranked[:20]],
        "rerank_call": {"seconds": 0.25, "billed_units": {"search_units": 1}},
    }


def test_canada_filter_runs_after_the_rerank(config, tmp_path):
    fake = ReversingReranker()
    catalogue, ranked = _ranked(config, 20, foreign=(1, 19))
    rows, _ = rerank_search(config, "q", ranked, catalogue, _cached(fake, tmp_path))
    assert len(fake.calls[0][1]) == 20  # foreign tools are still sent
    assert [r["embedding_rank"] for r in rows] == [20, 18, 17, 16]  # dropped from the top 5, not replaced


def test_no_rerank_call_when_the_threshold_leaves_nothing(config, tmp_path):
    fake = ReversingReranker()
    catalogue, ranked = _ranked(config, 5)
    strict = replace(config, search=Search(top_k=5, threshold=1.0, canada_filter=True))
    rows, trace = rerank_search(strict, "q", ranked, catalogue, _cached(fake, tmp_path))
    assert (rows, trace["candidates"], fake.calls) == ([], [], [])


def test_rerun_is_free_and_identical(config, tmp_path):
    fake = ReversingReranker()
    first_dir, first = run(config, PATH, runs_dir=tmp_path / "first", reranker=_cached(fake, tmp_path))
    assert len(fake.calls) == 30
    assert first["usage"]["rerank_http_requests"] == 30
    assert first["usage"]["rerank_billed_units"] == {"search_units": 30}
    assert first["candidate_recall"]["candidates"] == 20

    again_dir, again = run(config, PATH, runs_dir=tmp_path / "again", reranker=_cached(fake, tmp_path, allow_paid=False))
    assert len(fake.calls) == 30
    assert again["usage"]["rerank_http_requests"] == 0
    assert _results(again_dir) == _results(first_dir)  # includes the original call's duration


def test_uncached_run_stops_without_allow_paid(config, tmp_path):
    fake = ReversingReranker()
    with pytest.raises(MissingRerank):
        run(config, PATH, runs_dir=tmp_path / "runs", reranker=_cached(fake, tmp_path, allow_paid=False))
    assert fake.calls == []


def test_unsupported_reranker_is_rejected_before_any_run_folder(config, tmp_path):
    assert config.reranker is not None
    other = replace(config, reranker=replace(config.reranker, provider="voyage"))
    with pytest.raises(NotImplementedError, match="voyage"):
        run(other, PATH, runs_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_candidate_recall_counts_match_cases_only():
    cases = [{"id": i, "ideal": [{"id": "x"}]} for i in ("a", "b")] + [{"id": "n", "ideal": []}]
    results = [
        {"id": "a", "retrieval": "match", "candidates": ["x", "y"]},
        {"id": "b", "retrieval": "match", "candidates": ["y"]},
        {"id": "n", "retrieval": "no_match", "candidates": ["y"]},
    ]
    assert candidate_recall(results, cases) == {"count": 1, "of": 2, "missed": ["b"]}
