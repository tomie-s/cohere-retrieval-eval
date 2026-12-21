"""Scenario and language breakdowns, and the paired comparison of two runs."""

import json
import sys
from pathlib import Path

import pytest

from retrieval_eval.compare import CompareError, compare
from retrieval_eval.metrics import breakdown
from scripts import compare_runs


def _result(case_id: str, rank: int | None, language: str = "en", scenario: str = "clear") -> dict:
    return {
        "id": case_id, "scenario": scenario, "language": language, "retrieval": "match",
        "scores": {"first_rank": rank, "hit@1": rank == 1, "hit@3": bool(rank and rank <= 3),
                   "hit@5": bool(rank and rank <= 5), "mrr": 1 / rank if rank else 0.0},
    }


def _run(tmp: Path, name: str, results: list[dict], cases_sha: str = "abc") -> Path:
    run_dir = tmp / f"20261221T000000Z_{name}"
    run_dir.mkdir()
    manifest = {"experiment": name, "git": {"dirty": False}, "dataset": {"cases": {"sha256": cases_sha}}}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    no_match = {"id": "nm-01", "scenario": "no-match", "language": "en", "retrieval": "no_match",
                "scores": {"no_match_ok": None}}
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [*results, no_match]))
    return run_dir


def test_breakdown_counts_match_cases_per_group():
    results = [_result("a", 1), _result("b", None), _result("c", 2, language="fr")]
    assert breakdown(results, "language") == {
        "en": {"cases": 2, "hit@1": 1, "hit@3": 1, "hit@5": 1, "mrr": 0.5},
        "fr": {"cases": 1, "hit@1": 0, "hit@3": 1, "hit@5": 1, "mrr": 0.5},
    }


def test_compare_lists_rank_changes_and_discordant_hits(tmp_path):
    a = _run(tmp_path, "a_baseline", [_result("x", 1), _result("y", None), _result("z", 2)])
    b = _run(tmp_path, "b_cohere_embed", [_result("x", 3), _result("y", 1), _result("z", 2)])
    c = compare(a, b)
    assert c["match_cases"] == 3  # the no-match case is not paired
    assert [(r["id"], r["better"]) for r in c["rank_changed"]] == [("x", "a"), ("y", "b")]
    assert (c["a_better"], c["b_better"]) == (1, 1)
    assert c["hit@1_discordant"] == {"only_a": ["x"], "only_b": ["y"]}
    assert c["hit@5_discordant"] == {"only_a": [], "only_b": ["y"]}


def test_compare_refuses_runs_over_different_cases(tmp_path):
    a = _run(tmp_path, "a_baseline", [_result("x", 1)], cases_sha="one")
    b = _run(tmp_path, "b_cohere_embed", [_result("x", 1)], cases_sha="two")
    with pytest.raises(CompareError):
        compare(a, b)


def _unlabelled(case_id: str, rank: int | None) -> dict:
    return _result(case_id, rank) | {"scenario": None, "language": None}


def test_breakdown_labels_cases_without_tags():
    assert list(breakdown([_unlabelled("a", 1)], "scenario")) == ["unlabelled"]


def test_cli_prints_comparison_for_cases_without_tags(tmp_path, monkeypatch, capsys):
    # engine-v1.0 cases have no scenario or language, which the runner records as null
    a = _run(tmp_path, "a_engine_parity", [_unlabelled("x", 1), _unlabelled("y", None)])
    b = _run(tmp_path, "a_engine_parity_variant", [_unlabelled("x", 2), _unlabelled("y", None)])
    monkeypatch.setattr(sys, "argv", ["compare_runs.py", str(a), str(b)])
    assert compare_runs.main() == 0
    out = capsys.readouterr().out
    assert "1 of 2 cases changed first correct rank" in out
    assert "x         unlabelled   unlabelled" in out
