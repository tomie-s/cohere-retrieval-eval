"""Compares the generators of one experiment from their saved runs, with a count for every run so
the variation between runs is visible. Every response is re-scored with the current checks, so a
fixed check applies to old runs too."""

import json
import math
import statistics
from dataclasses import replace
from pathlib import Path

from retrieval_eval.cohere_client import INVALID_TOOL_GENERATION
from retrieval_eval.config import GenerationConfig, GeneratorConfig
from retrieval_eval.generation_scores import HARD_CHECKS, SOFT_CHECKS, case_checks, category_precision, failure_labels
from retrieval_eval.manifest import RUNS_DIR, dataset, models, prompt_hash, retrieval_dependency
from retrieval_eval.parity import rescore


class CompareError(ValueError):
    pass


def _setup(models: list[dict], prompt: dict, data: dict, retrieval: dict) -> dict:
    """The parts of a manifest that decide a run's results. An option that is not set is left out,
    since a run made before the option existed does not list it. Of the retrieval config's file only the
    catalogue is kept: its other settings are listed one by one, and its description changes nothing."""
    return {
        "model settings": [{k: v for k, v in m.items() if v is not None} for m in models],
        "prompt": prompt,
        "dataset": data,
        "retrieval": {k: v for k, v in retrieval.items() if k != "config"}
        | {"catalogue": retrieval["config"]["contents"]["dataset"]["catalogue"]},
    }


def check_setup(config: GenerationConfig, generator: GeneratorConfig, run_dir: Path) -> None:
    """Stops if a saved run was made with other settings than the config has now. It is an error, not
    a reason to skip the run, because an older run could then take its place unnoticed."""
    saved = json.loads((run_dir / "manifest.json").read_text())
    then = _setup(saved["models"], saved["prompt"], saved["dataset"], saved["retrieval"])
    now = _setup(models(replace(config, generators=(generator,))), prompt_hash(config), dataset(config),
                 retrieval_dependency(config.retrieval))
    if changed := [part for part in now if then[part] != now[part]]:
        raise CompareError(f"{run_dir.name} does not match {config.name}: {', '.join(changed)} changed since the run")


def finished_runs(config: GenerationConfig, generator: GeneratorConfig, runs_dir: Path = RUNS_DIR) -> list[Path]:
    """The latest finished run for each of the config's repeats, in repeat order. Repeats not run yet
    are left out, so the caller has to say when there are fewer than planned. Every run is checked
    against the config."""
    found = []
    for repeat in range(1, config.runs + 1):
        runs = sorted(p.parent for p in runs_dir.glob(f"*Z_{config.name}_{generator.model}_run{repeat}/summary.json"))
        found += runs[-1:]
    if not found:
        raise CompareError(f"no finished run of {config.name} with {generator.model}")
    for run_dir in found:
        check_setup(config, generator, run_dir)
    return found


def load_run(run_dir: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, (run_dir / "results.jsonl").read_text().splitlines())}


def _breakdown(scores: list[dict], cases: dict[str, dict], field: str) -> dict:
    """Per value of a case field: scored cases, and how many passed every check in each run. Empty for
    the engine's own cases, which do not have the field."""
    groups: dict[str, list[str]] = {}
    for cid, case in cases.items():
        if case["scored"] and field in case:
            groups.setdefault(case[field], []).append(cid)
    return {
        value: {"cases": len(ids), "clean": [sum(not failure_labels(cases[i], run[i]) for i in ids) for run in scores]}
        for value, ids in sorted(groups.items())
    }


def summarize_model(runs: list[dict[str, dict]], cases: dict[str, dict], catalogue: dict[str, dict]) -> dict:
    """runs: each run's saved rows by case id."""
    for rows in runs:
        if rows.keys() != cases.keys():
            raise CompareError(f"a run has {len(rows)} cases, the dataset has {len(cases)}")
    scores = [rescore(rows, cases, catalogue) for rows in runs]
    checks = [case_checks(s, cases) for s in scores]
    usages = [r["usage"] for rows in runs for r in rows.values()]
    steps = [step for rows in runs for r in rows.values() for step in r["steps"]]
    seconds = sorted(u["model_seconds"] for u in usages)
    failures: dict[str, list[list[str]]] = {}
    for cid, case in cases.items():
        if any(labels := [failure_labels(case, s[cid]) for s in scores]):
            failures[cid] = labels
    units = sorted({unit for u in usages for unit in u["billed_units"]})
    return {
        # Some checks apply only to recommendations, so the number of cases can differ between runs.
        "checks": {name: [{"passed": sum(c[name].values()), "of": len(c[name])} for c in checks]
                   for name in (*HARD_CHECKS, *SOFT_CHECKS)},
        "category_precision": [category_precision(s, cases) for s in scores],
        "by_scenario": _breakdown(scores, cases, "scenario"),
        "by_language": _breakdown(scores, cases, "language"),
        "model_seconds": {
            "median": round(statistics.median(seconds), 2),
            "p95": round(seconds[math.ceil(0.95 * len(seconds)) - 1], 2),
            "slowest": round(seconds[-1], 2),
        },
        "per_case": {
            "model_calls": round(statistics.mean(u["model_calls"] for u in usages), 2),
            "searches": round(statistics.mean(u["searches"] for u in usages), 2),
            **{unit: round(sum(u["billed_units"].get(unit, 0) for u in usages) / len(usages)) for unit in units},
        },
        "totals": {
            "requests": sum(u["requests"] for u in usages),
            "retries": sum(u["retries"] for u in usages),
            "rejected_calls": sum("error" in s for s in steps),
            "unreadable_calls": sum(s.get("no_tool_call") == INVALID_TOOL_GENERATION for s in steps),
            "replies_without_a_call": sum(s.get("no_tool_call", INVALID_TOOL_GENERATION) != INVALID_TOOL_GENERATION
                                          for s in steps),
            "dropped_calls": sum(s.get("dropped_calls", 0) for s in steps),
        },
        "outcomes": {o: sum(u["outcome"] == o for u in usages) for o in sorted({u["outcome"] for u in usages})},
        "failures": failures,
    }
