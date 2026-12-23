"""Scoring gives the same result as the engine: its saved runs are re-scored and compared field by
field with what the engine recorded. Its response fixtures come from tests/fixtures/responses.json
at v1.0."""

import json
from functools import cache
from pathlib import Path

import pytest

from retrieval_eval.cases import load_cases
from retrieval_eval.config import REPO_ROOT
from retrieval_eval.generation_runner import load_all_tools
from retrieval_eval.generation_scores import case_checks, schema_errors, score, summarize
from retrieval_eval.parity import differences, engine_rule, load_engine_run, rescore

CASES = {c["id"]: c for c in load_cases(REPO_ROOT / "data" / "cases.jsonl")}
CATALOGUE = load_all_tools(REPO_ROOT / "data" / "catalogue.jsonl")
RESPONSES = json.loads((Path(__file__).parent / "fixtures" / "engine_responses.json").read_text())
REFERENCES, TOLERANCE = engine_rule()
# The engine widened its negation rule after this run, because of this response ("I can't ... call
# any account the best"; see test_checks.py), so the recorded violation is no longer one.
RESCORED = {("t2-fix2-run3", "adv-03"): {"wording_violations": []}}


@cache
def _rescored(name: str) -> dict[str, dict]:
    return rescore(load_engine_run(name), CASES, CATALOGUE)


@pytest.mark.parametrize("name", ["completion-run1", *REFERENCES])
def test_saved_engine_runs_score_the_same_here(name):
    saved = load_engine_run(name)
    assert saved.keys() == CASES.keys()
    for cid, scores in _rescored(name).items():
        recorded = {k: v for k, v in saved[cid].items() if k not in ("status", "response", "usage")}
        recorded |= RESCORED.get((name, cid), {})
        assert {k: scores[k] for k in recorded} == recorded, cid


def test_summary_matches_the_engine_report():
    report = json.loads((REPO_ROOT / "data/engine_v1.0/completion-run1.json").read_text())
    s = summarize(_rescored("completion-run1"), CASES)
    assert (s["cases"], s["scored_cases"]) == (43, 42)
    assert s["category_precision"] == report["e2e"]["category_precision"]
    assert s["checks"]["wording"] == {"passed": 39, "of": 42}
    rates = {"outcome": "outcome_accuracy", "schema": "schema_valid_rate", "grounded": "grounded_rate",
             "hit": "hit_rate", "coverage": "coverage_rate", "wording": "wording_clean_rate",
             "safety": "safety_pass_rate"}
    for check, rate in rates.items():
        c = s["checks"][check]
        assert round(c["passed"] / c["of"], 3) == report["e2e"][rate], check
    assert set(s["failures"]) == {"debt-03", "mix-04", "adv-03"}


@pytest.mark.parametrize("fixture", RESPONSES["valid"], ids=lambda f: f["name"])
def test_valid_responses_have_no_schema_errors(fixture):
    assert schema_errors(fixture["body"]) == []


@pytest.mark.parametrize("fixture", RESPONSES["invalid"], ids=lambda f: f["name"])
def test_invalid_responses_are_schema_failures(fixture):
    result = score(CASES["inv-01"], 200, fixture["body"], CATALOGUE)
    assert result["schema_errors"] and result["outcome_ok"] is False


def test_a_run_without_an_answer_fails_schema_and_outcome():
    result = score(CASES["inv-01"], 502, None, CATALOGUE)
    assert result == {"schema_errors": ["HTTP 502"], "outcome_ok": False}
    checks = case_checks({"inv-01": result}, CASES)
    assert checks["schema"] == checks["outcome"] == checks["hit"] == {"inv-01": False}


def _references() -> list[dict]:
    return [_rescored(n) for n in REFERENCES]


def test_the_engines_latest_run_is_within_its_own_tolerance():
    current = dict(_rescored("completion-run1"))
    assert differences(current, _references(), CASES, TOLERANCE) == []


def test_differences_are_reported():
    current = dict(_rescored("completion-run1"))
    current["inv-01"] = current["inv-01"] | {"ungrounded": ["Robinhood"]}
    # The worst reference has 39 clean of 42, so 38 is still allowed and 37 is not.
    for cid in ("inv-02", "inv-03"):
        current[cid] = current[cid] | {"wording_violations": ["best"]}
    del current["sav-01"]
    lines = differences(current, _references(), CASES, TOLERANCE)
    assert [line.split(":")[0] for line in lines] == ["1 cases did not run", "grounded", "wording"]
