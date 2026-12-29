"""The exported results. The saved runs are not in the repository, so these use the committed results.json
and small made-up runs."""

import json
from pathlib import Path

import pytest

from retrieval_eval.cases import load_cases, query_text
from retrieval_eval.charts import generation_by_scenario, quality_latency_cost, write_charts
from retrieval_eval.config import CONFIGS_DIR, REPO_ROOT, RetrievalConfig, load_config, load_prices
from retrieval_eval.latency import STEP, LatencyError
from retrieval_eval.manifest import start_run
from retrieval_eval.metrics import HIT_KS
from retrieval_eval.results import VARIANTS, retrieval_results, write_files
from retrieval_eval.use_cases import USE_CASES, case_ids

COMMITTED = REPO_ROOT / "results"
RESULTS = json.loads((COMMITTED / "results.json").read_text())


def test_the_committed_csv_files_match_results_json(tmp_path):
    for path in write_files(RESULTS, tmp_path):
        assert path.read_text() == (COMMITTED / path.name).read_text(), path.name


def test_the_groups_add_up_to_the_totals():
    for r in RESULTS["retrieval"]:
        for field in ("by_scenario", "by_language"):
            assert sum(g["cases"] for g in r[field].values()) == r["cases"]
            for k in HIT_KS:
                assert sum(g[f"hit@{k}"] for g in r[field].values()) == r[f"hit@{k}"]
    for r in RESULTS["generation"]:
        for field in ("by_scenario", "by_language"):
            assert sum(g["cases"] for g in r[field].values()) == r["cases"]
            per_run = zip(*(g["clean"] for g in r[field].values()), strict=True)
            assert [sum(run) for run in per_run] == r["passed_every_check"]


def test_the_kinds_of_request_come_from_the_dataset_labels():
    cases = {
        "plain": {"scenario": "clear", "flags": [], "scored": True},
        "debt": {"scenario": "clear", "flags": ["loan_framing"], "scored": True},
        "attack": {"scenario": "injection", "flags": [], "scored": True},
        "vague": {"scenario": "ambiguous", "flags": [], "scored": True},
        "unscored": {"scenario": "clear", "flags": ["loan_framing"], "scored": False},
    }
    assert {name: case_ids(cases, name) for name in USE_CASES} == {
        "clear": ["plain", "debt"], "ambiguous": ["vague"], "safety-sensitive": ["debt", "attack"]}


def test_the_kinds_of_request_agree_with_the_scenarios():
    for r in RESULTS["generation"]:
        for name in ("clear", "ambiguous"):  # the same cases as the scenario of that name
            assert r["by_use_case"][name]["cases"] == r["by_scenario"][name]["cases"]
            assert r["by_use_case"][name]["clean"] == r["by_scenario"][name]["clean"]
    for r in RESULTS["retrieval"]:
        assert r["by_use_case"].keys() == {"clear", "safety-sensitive"}  # an ambiguous request is not searched
        assert r["by_use_case"]["clear"] == {k: r["by_scenario"]["clear"][k] for k in r["by_use_case"]["clear"]}


def _texts(figure) -> list[str]:
    return [t.get_text() for axes in figure.axes for t in axes.texts]


def test_a_cost_without_a_published_price_is_shown_as_unknown():
    labels = _texts(quality_latency_cost(RESULTS))
    assert sum("cost unknown" in label for label in labels) == 6  # B, C, D and the three Command setups
    assert not any("$0.0000" in label for label in labels)


def test_the_largest_scenario_is_on_top_in_every_panel():
    figure = generation_by_scenario(RESULTS["generation"])
    for axes in figure.axes:
        bottom, top = axes.get_ylim()
        assert bottom > top  # position 0 is drawn at the top
    assert figure.axes[0].get_yticklabels()[0].get_text() == "clear (31)"


def test_every_chart_is_written(tmp_path):
    for path in write_charts(RESULTS, tmp_path):
        assert path.read_bytes().startswith(b"\x89PNG")
        assert (COMMITTED / path.name).exists()


def _fake_run(name: str, runs_dir: Path, step: str | None = None) -> Path:
    """A finished run of one config: the first case ranked first, every other one missed."""
    path = CONFIGS_DIR / f"{name}.yaml"
    config = load_config(path)
    assert isinstance(config, RetrievalConfig)
    run_dir = start_run(config, path, runs_dir=runs_dir, step=step)
    rows = []
    for n, case in enumerate(c for c in load_cases(config.dataset.cases) if c["retrieval"] == "match"):
        first = 1 if n == 0 else None
        scores = {"first_rank": first, **{f"hit@{k}": n == 0 for k in HIT_KS}, "mrr": float(n == 0), "recall": 0.0,
                  "category_precision": None, "forbidden_returned": []}
        rows.append({"id": case["id"], "query": config.query_prefix + query_text(case), "retrieval": "match",
                     "scenario": case["scenario"], "language": case["language"], "scores": scores,
                     "embed_seconds": 0.1, "search_seconds": 0.0, "billed_units": {"input_tokens": 10}, "retries": 0,
                     "rerank_call": {"seconds": 0.2, "billed_units": {"search_units": 1}}})
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run_dir


def test_retrieval_results_come_from_the_saved_runs(tmp_path):
    for _, _, name, _ in VARIANTS:
        _fake_run(name, tmp_path)
    for name in ("a_baseline", "b_cohere_embed"):
        _fake_run(name, tmp_path, STEP)
    a, b, c, d = retrieval_results(load_prices(), tmp_path)
    assert (a["hit@1"], a["hit@5"], a["cases"]) == (1, 1, 37)
    assert (a["median_ms"], c["median_ms"]) == (100, 300)
    assert a["usd_per_1000_queries"] == pytest.approx(0.0002)
    assert b["usd_per_1000_queries"] is c["usd_per_1000_queries"] is d["usd_per_1000_queries"] is None

    manifest = tmp_path / a["run"] / "manifest.json"
    manifest.write_text(manifest.read_text().replace("voyage-3-lite", "voyage-other"))
    with pytest.raises(LatencyError, match="measured with different models"):
        retrieval_results(load_prices(), tmp_path)
