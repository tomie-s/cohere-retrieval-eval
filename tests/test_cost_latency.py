"""Price table checks, cost from billed units, and per-query latency. Offline: fake embedders."""

import json
from dataclasses import replace

import pytest
import yaml

from retrieval_eval.compare import resolve_run
from retrieval_eval.config import CONFIGS_DIR, ConfigError, RetrievalConfig, load_config, load_prices
from retrieval_eval.cost import CostError, cost_usd
from retrieval_eval.interfaces import Embeddings
from retrieval_eval.latency import LatencyError, measure_queries, percentile, variant_report
from retrieval_eval.manifest import start_run

PRICES = {"checked": "2026-12-22", "models": {
    "voyage-3-lite": {"source": "s", "units": {"input_tokens": {"usd": 0.02, "per": 1_000_000}}},
    "rerank-v3.5": {"source": "s", "units": {"search_units": {"usd": None, "per": 1000}}},
}}


def _config(name: str) -> RetrievalConfig:
    config = load_config(CONFIGS_DIR / f"{name}.yaml")
    assert isinstance(config, RetrievalConfig)
    return config


def test_cost_from_billed_units():
    assert cost_usd("voyage-3-lite", {"input_tokens": 500_000}, PRICES) == pytest.approx(0.01)


def test_unpublished_price_or_unrecorded_units_are_unknown_not_zero():
    assert cost_usd("rerank-v3.5", {"search_units": 42}, PRICES) is None
    assert cost_usd("voyage-3-lite", None, PRICES) is None
    assert cost_usd("voyage-3-lite", {}, PRICES) is None


def test_unit_or_model_missing_from_the_price_table_fails():
    with pytest.raises(CostError, match="tokens"):
        cost_usd("voyage-3-lite", {"tokens": 5}, PRICES)
    with pytest.raises(CostError, match="search_units"):
        cost_usd("rerank-v3.5", {"search_unit": 5}, PRICES)  # even when the price itself is unknown
    with pytest.raises(CostError, match="nope"):
        cost_usd("nope", {"input_tokens": 5}, PRICES)


@pytest.mark.parametrize("change, error", [
    (lambda m: m.pop("source"), "source"),
    (lambda m: m.pop("units"), "units"),
    (lambda m: m.update(units={}), "at least one"),
    (lambda m: m["units"]["input_tokens"].pop("usd"), "missing"),
    (lambda m: m["units"]["input_tokens"].pop("per"), "missing"),
    (lambda m: m["units"]["input_tokens"].update(per=0), "positive"),
    (lambda m: m["units"]["input_tokens"].update(usd="0.02"), "usd"),
    (lambda m: m["units"]["input_tokens"].update(usd=-1), "usd"),
    (lambda m: m.update(unit="typo"), "unknown"),
])
def test_malformed_price_table_is_rejected(tmp_path, change, error):
    table = json.loads(json.dumps(PRICES))
    path = tmp_path / "prices.yaml"
    path.write_text(yaml.safe_dump(table))
    assert load_prices(path) == table
    change(table["models"]["voyage-3-lite"])
    path.write_text(yaml.safe_dump(table))
    with pytest.raises(ConfigError, match=error):
        load_prices(path)


def test_percentile_is_a_measured_value():
    values = [float(n) for n in range(42, 0, -1)]
    assert percentile(values, 95) == 40.0
    assert percentile([7.0], 95) == 7.0


class FakeEmbedder:
    provider, model, dimension = "voyage", "voyage-3-lite", 512

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts, input_type):
        assert input_type == "query"
        self.calls.append(texts)
        return Embeddings([[1.0] * 512], {"input_tokens": 20}, seconds=0.1)


@pytest.fixture
def latency_run(tmp_path):
    fake = FakeEmbedder()
    config = _config("a_baseline")
    return fake, measure_queries(config, CONFIGS_DIR / "a_baseline.yaml", allow_paid=True, runs_dir=tmp_path, embedder=fake)


def test_each_query_is_embedded_alone_after_one_warm_up(latency_run):
    fake, run_dir = latency_run
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]
    assert fake.calls == [["warm-up"]] + [[r["query"]] for r in rows]
    assert len(rows) == 42
    assert all(r["embed_seconds"] == 0.1 and r["search_seconds"] > 0 for r in rows)


def test_measuring_needs_allow_paid_and_a_config_without_reranker(tmp_path):
    fake = FakeEmbedder()
    for name, allow_paid in (("a_baseline", False), ("c_voyage_rerank", True)):
        with pytest.raises(LatencyError):
            measure_queries(_config(name), CONFIGS_DIR / f"{name}.yaml", allow_paid, tmp_path, fake)
    assert fake.calls == [] and list(tmp_path.iterdir()) == []


def _rerank_run(tmp_path, latency_run_dir, **change):
    rows = [json.loads(line) for line in (latency_run_dir / "results.jsonl").read_text().splitlines()]
    call = {"seconds": 0.3, "billed_units": {"search_units": 1}} | change
    run_dir = start_run(_config("c_voyage_rerank"), CONFIGS_DIR / "c_voyage_rerank.yaml", runs_dir=tmp_path)
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps({"id": r["id"], "query": r["query"], "rerank_call": call}) + "\n" for r in rows))
    return run_dir


def test_report_adds_rerank_time_and_units_per_query(tmp_path, latency_run):
    _, run_dir = latency_run
    plain = variant_report(_config("a_baseline"), run_dir, None, PRICES)
    assert plain["rerank"] is None
    assert plain["per_1000"] == [
        {"model": "voyage-3-lite", "units": {"input_tokens": 20_000.0}, "usd": pytest.approx(0.0004)}]

    reranked = variant_report(_config("c_voyage_rerank"), run_dir, _rerank_run(tmp_path, run_dir), PRICES)
    assert reranked["total"]["median"] == pytest.approx(plain["total"]["median"] + 0.3)
    assert reranked["per_1000"][1] == {"model": "rerank-v3.5", "units": {"search_units": 1000.0}, "usd": None}


def test_report_rejects_missing_timings_and_the_wrong_embedder(tmp_path, latency_run):
    _, run_dir = latency_run
    with pytest.raises(LatencyError, match="no recorded rerank call"):
        variant_report(_config("c_voyage_rerank"), run_dir, _rerank_run(tmp_path, run_dir, seconds=None), PRICES)
    with pytest.raises(LatencyError, match="different models"):
        variant_report(_config("b_cohere_embed"), run_dir, None, PRICES)
    with pytest.raises(LatencyError, match="exactly when"):
        variant_report(_config("c_voyage_rerank"), run_dir, None, PRICES)


def test_an_interrupted_run_never_counts_as_complete(tmp_path, latency_run):
    _, complete = latency_run

    class FailsPartway(FakeEmbedder):
        def embed(self, texts, input_type):
            if len(self.calls) == 5:
                raise RuntimeError("connection lost")
            return super().embed(texts, input_type)

    runs = tmp_path / "later"
    with pytest.raises(RuntimeError, match="connection lost"):
        measure_queries(_config("a_baseline"), CONFIGS_DIR / "a_baseline.yaml", True, runs, FailsPartway())
    (interrupted,) = runs.iterdir()
    assert not (interrupted / "results.jsonl").exists()
    assert len((interrupted / "results.partial.jsonl").read_text().splitlines()) == 4

    interrupted.rename(tmp_path / "99991231T000000Z_a_baseline_query-latency")  # newer than the complete run
    assert resolve_run("a_baseline_query-latency", tmp_path) == complete


@pytest.mark.parametrize("change, error", [
    (lambda c: replace(c, embedder=replace(c.embedder, dimension=1024)), "different models"),
    (lambda c: replace(c, query_prefix="Other: "), "query prefix"),
    (lambda c: replace(c, search=replace(c.search, top_k=3)), "search settings"),
    (lambda c: replace(c, dataset=replace(c.dataset, version="v2")), "dataset"),
])
def test_report_rejects_timings_from_other_settings(latency_run, change, error):
    _, run_dir = latency_run
    config = _config("a_baseline")
    variant_report(config, run_dir, None, PRICES)
    with pytest.raises(LatencyError, match=error):
        variant_report(change(config), run_dir, None, PRICES)


def test_report_rejects_rerank_timings_from_another_n(tmp_path, latency_run):
    _, run_dir = latency_run
    rerank_run = _rerank_run(tmp_path, run_dir)
    with pytest.raises(LatencyError, match="c_voyage_rerank was measured with different models"):
        variant_report(_config("c_voyage_rerank_n10"), run_dir, rerank_run, PRICES)
