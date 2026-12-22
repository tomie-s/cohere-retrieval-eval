"""Scenario and language breakdowns, and the paired comparison of two runs."""

import json
import sys
from pathlib import Path

import pytest

from retrieval_eval.compare import CompareError, compare, rank_table, resolve_run
from retrieval_eval.metrics import breakdown
from scripts import compare_runs, rank_table as rank_table_script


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


def test_rank_table_lines_up_match_cases_in_run_order(tmp_path, monkeypatch, capsys):
    a = _run(tmp_path, "a", [_result("x", 1), _result("y", None), _result("z", 2)])
    b = _run(tmp_path, "b", [_result("z", 2), _result("y", None), _result("x", 4)])  # order must not matter
    c = _run(tmp_path, "c", [_result("x", None), _result("y", None), _result("z", 2)])
    table = rank_table([a, b, c])
    assert [r["experiment"] for r in table["runs"]] == ["a", "b", "c"]
    assert {r["id"]: r["ranks"] for r in table["rows"]} == {"x": [1, 4, None], "y": [None] * 3, "z": [2, 2, 2]}

    monkeypatch.setattr(sys, "argv", ["rank_table.py", "--disagree", str(a), str(b), str(c)])
    assert rank_table_script.main() == 0
    out = capsys.readouterr().out
    assert "| x | clear | en | 1 | 4 | miss |" in out
    assert "| z |" not in out
    assert "Ranks differ on 1 of 3 cases. Every run misses 1." in out


def test_rank_table_refuses_runs_over_different_cases(tmp_path):
    a = _run(tmp_path, "a", [_result("x", 1)], cases_sha="one")
    b = _run(tmp_path, "b", [_result("x", 1)], cases_sha="two")
    with pytest.raises(CompareError):
        rank_table([a, b])


def test_resolve_run_takes_the_latest_full_run(tmp_path):
    for stamp, full in (("20261221T000000Z", True), ("20261222T000000Z", True), ("20261223T000000Z", False)):
        run_dir = tmp_path / f"{stamp}_a_baseline"
        run_dir.mkdir()
        if full:
            (run_dir / "results.jsonl").write_text("")
    assert resolve_run("a_baseline", tmp_path).name == "20261222T000000Z_a_baseline"
    with pytest.raises(CompareError, match="nope"):
        resolve_run("nope", tmp_path)
