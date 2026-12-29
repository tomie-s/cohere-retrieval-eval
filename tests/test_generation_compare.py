import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from retrieval_eval.cases import load_cases
from retrieval_eval.config import CONFIGS_DIR, REPO_ROOT, GenerationConfig, GeneratorConfig, load_config
from retrieval_eval.generation_compare import CompareError, finished_runs, summarize_model
from retrieval_eval.generation_runner import load_all_tools
from retrieval_eval.manifest import build_manifest
from scripts import compare_generation

CATALOGUE = load_all_tools(REPO_ROOT / "data" / "catalogue.jsonl")
CASES = {c["id"]: c for c in load_cases(REPO_ROOT / "data" / "cases_v1.jsonl") if c["id"] in ("amb-01", "inv-01")}

PRICES = {"models": {"m": {"units": {"input_tokens": {"usd": 1.0, "per": 10}}}}}


def row(response: dict | None, seconds: float, steps: list[dict] | None = None) -> dict:
    return {"status": 200 if response else 502, "response": response, "steps": steps or [], "usage": {
        "model_seconds": seconds, "model_calls": 2, "searches": 1, "requests": 2, "retries": 0,
        "billed_units": {"input_tokens": 10}, "outcome": response["type"] if response else "agent_exhausted"}}


ASKED = {"type": "clarification", "question": "What is your goal?"}


def test_counts_are_kept_per_run():
    runs = [
        {"amb-01": row(ASKED, 1.0), "inv-01": row(ASKED, 2.0, [{"tool": "x", "error": "e", "dropped_calls": 2}])},
        {"amb-01": row(None, 9.0, [{"no_tool_call": "COMPLETE"}, {"no_tool_call": "INVALID_TOOL_GENERATION"}]), "inv-01": row(ASKED, 3.0)},
    ]
    s = summarize_model(runs, CASES, CATALOGUE, "m", PRICES)
    assert s["checks"]["outcome"] == [{"passed": 1, "of": 2}, {"passed": 0, "of": 2}]
    assert s["by_scenario"]["ambiguous"] == {"cases": 1, "clean": [1, 0]}
    assert s["by_scenario"]["clear"] == {"cases": 1, "clean": [0, 0]}
    assert s["model_seconds"] == {"median": 2.5, "p95": 9.0, "slowest": 9.0}
    assert s["totals"] == {"requests": 8, "retries": 0, "rejected_calls": 1, "unreadable_calls": 1,
                           "replies_without_a_call": 1,
                           "dropped_calls": 2}
    assert s["outcomes"] == {"agent_exhausted": 1, "clarification": 3}
    assert s["failures"]["amb-01"][0] == [] and s["failures"]["amb-01"][1]


def test_cases_without_a_scenario_or_language_have_no_breakdown():
    cases = {cid: {k: v for k, v in c.items() if k not in ("scenario", "language")} for cid, c in CASES.items()}
    s = summarize_model([{cid: row(ASKED, 1.0) for cid in cases}], cases, CATALOGUE, "m", PRICES)
    assert s["by_scenario"] == s["by_language"] == {}
    assert s["checks"]["outcome"] == [{"passed": 1, "of": 2}]


def test_cost_per_clean_case_includes_the_failed_cases():
    [r] = summarize_model([{cid: row(ASKED, 1.0) for cid in CASES}], CASES, CATALOGUE, "m", PRICES)["per_clean_case"]
    assert r == {"clean": 1, "tokens": 20, "usd": 2.0}  # 2 cases at 10 tokens each, and 1 was clean
    unpublished = {"models": {"m": {"units": {"input_tokens": {"usd": None, "per": 10}}}}}
    [r] = summarize_model([{cid: row(ASKED, 1.0) for cid in CASES}], CASES, CATALOGUE, "m", unpublished)["per_clean_case"]
    assert r == {"clean": 1, "tokens": 20, "usd": None}
    [r] = summarize_model([{cid: row(None, 1.0) for cid in CASES}], CASES, CATALOGUE, "m", PRICES)["per_clean_case"]
    assert r == {"clean": 0, "tokens": None, "usd": None}


def test_a_case_without_recorded_usage_makes_the_total_unknown():
    rows = {cid: row(ASKED, 1.0) for cid in CASES}
    rows["inv-01"]["usage"]["billed_units"] = {}
    [r] = summarize_model([rows], CASES, CATALOGUE, "m", PRICES)["per_clean_case"]
    assert r == {"clean": 1, "tokens": None, "usd": None}


def test_a_run_with_no_valid_answer_keeps_every_check():
    s = summarize_model([{cid: row(None, 1.0) for cid in CASES}], CASES, CATALOGUE, "m", PRICES)
    assert s["checks"]["no_markup"] == [{"passed": 0, "of": 0}]


def test_the_engines_checks_can_still_be_used():
    asked = {"type": "clarification", "question": "Is the <co>best</co: 0:[0]> goal saving?"}
    runs = [{cid: row(asked, 1.0) for cid in CASES}]
    reviewed = summarize_model(runs, CASES, CATALOGUE, "m", PRICES)
    engine = summarize_model(runs, CASES, CATALOGUE, "m", PRICES, engine_checks=True)
    assert reviewed["checks"]["no_markup"] == [{"passed": 0, "of": 2}]
    assert "no_markup" not in engine["checks"]


def test_an_incomplete_run_is_refused():
    with pytest.raises(CompareError, match="1 cases"):
        summarize_model([{"amb-01": row(ASKED, 1.0)}], CASES, CATALOGUE, "m", PRICES)


GENERATOR = GeneratorConfig("cohere", "m")


@pytest.fixture
def config(tmp_path) -> GenerationConfig:
    """The real config with one generator, and its own copies of the files a test changes."""
    config = load_config(CONFIGS_DIR / "e_generation.yaml")
    assert isinstance(config, GenerationConfig)
    prompt, cases = tmp_path / "prompt.txt", tmp_path / "cases.jsonl"
    prompt.write_bytes(config.system_prompt.read_bytes())
    cases.write_bytes(config.dataset.cases.read_bytes())
    return replace(config, generators=(GENERATOR,), runs=2, system_prompt=prompt,
                   dataset=replace(config.dataset, cases=cases))


def finish(config: GenerationConfig, runs_dir: Path, name: str) -> Path:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    manifest = build_manifest(config, CONFIGS_DIR / "e_generation.yaml", name, datetime.now(UTC))
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    (run_dir / "summary.json").write_text("{}")
    return run_dir


def test_the_latest_finished_run_of_each_repeat_is_used(config, tmp_path):
    runs = tmp_path / "runs"
    names = ["20260101T000000Z_e_generation_m_run1", "20260102T000000Z_e_generation_m_run1",
             "20260101T000000Z_e_generation_m_run2", "20260103T000000Z_e_generation_m_run1_partial"]
    for name in names:
        finish(config, runs, name)
    (runs / "20260104T000000Z_e_generation_m_run2").mkdir()  # stopped early: no summary
    assert [d.name for d in finished_runs(config, GENERATOR, runs)] == [names[1], names[2]]
    assert len(finished_runs(replace(config, runs=3), GENERATOR, runs)) == 2  # run 3 not made yet
    with pytest.raises(CompareError, match="no finished run of"):
        finished_runs(config, GeneratorConfig("cohere", "other"), runs)


@pytest.mark.parametrize("part", ["tool_choice", "citations", "prompt", "dataset", "retrieval", "catalogue"])
def test_a_run_made_with_other_settings_is_refused(config, tmp_path, part):
    finish(config, tmp_path / "runs", "20260101T000000Z_e_generation_m_run1")
    generator, changed = GENERATOR, part
    if part == "tool_choice":
        generator, changed = replace(GENERATOR, tool_choice="REQUIRED"), "model settings"
    elif part == "citations":
        generator, changed = replace(GENERATOR, citations="OFF"), "model settings"
    elif part == "prompt":
        config.system_prompt.write_text("Something else")
    elif part == "dataset":
        config.dataset.cases.write_text(config.dataset.cases.read_text() + "\n")
    elif part == "catalogue":  # the saved run searched another one
        path = tmp_path / "runs" / "20260101T000000Z_e_generation_m_run1" / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["retrieval"]["config"]["contents"]["dataset"]["catalogue"] = "data/other.jsonl"
        path.write_text(json.dumps(manifest))
        changed = "retrieval"
    else:
        search = replace(config.retrieval.search, top_k=4)
        config = replace(config, retrieval=replace(config.retrieval, search=search))
    with pytest.raises(CompareError, match=f"_run1 does not match e_generation: {changed} changed"):
        finished_runs(config, generator, tmp_path / "runs")


def test_a_forced_run_is_refused_for_the_default_settings(config, tmp_path):
    forced = replace(config, generators=(replace(GENERATOR, tool_choice="REQUIRED"),))
    finish(forced, tmp_path / "runs", "20260101T000000Z_e_generation_m_run1")
    with pytest.raises(CompareError, match="model settings changed"):
        finished_runs(config, GENERATOR, tmp_path / "runs")


def test_changes_that_cannot_affect_results_are_accepted(config, tmp_path):
    run_dir = finish(config, tmp_path / "runs", "20260101T000000Z_e_generation_m_run1")
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    [model] = manifest["models"]
    del model["tool_choice"], model["citations"]  # made before these options existed
    manifest["retrieval"]["config"]["sha256"] = "another description"
    path.write_text(json.dumps(manifest))
    assert finished_runs(replace(config, description="Reworded", runs=5), GENERATOR, tmp_path / "runs") == [run_dir]


def test_configs_with_the_same_model_and_options_get_their_own_columns(tmp_path, monkeypatch, capsys):
    raw = yaml.safe_load((CONFIGS_DIR / "e_generation.yaml").read_text())
    raw |= {"generators": [{"provider": "cohere", "model": "m"}], "runs": 1}
    paths = [tmp_path / "first.yaml", tmp_path / "second.yaml"]
    for path in paths:
        path.write_text(yaml.safe_dump(raw | {"name": path.stem}))
    cases = load_cases(REPO_ROOT / "data" / "cases_v1.jsonl")
    seconds = {"first": 1.25, "second": 8.75}
    monkeypatch.setattr(compare_generation, "finished_runs", lambda config, generator: [
        finish(config, tmp_path / "runs", f"20260101T000000Z_{config.name}_m_run1")])
    monkeypatch.setattr(compare_generation, "load_run", lambda run_dir: {
        c["id"]: row(ASKED, seconds[run_dir.name.split("_")[1]]) for c in cases})
    monkeypatch.setattr(compare_generation, "load_prices", lambda: PRICES)
    monkeypatch.setattr(sys, "argv", ["compare_generation.py", *map(str, paths)])
    assert compare_generation.main() == 0
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["first", "second"] in lines and ["m", "m"] in lines
    assert ["median", "1.25", "8.75"] in lines
