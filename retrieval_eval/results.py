"""Collects the results of every reported setup from its latest saved runs: retrieval variants A to D
and the agent setups of variant E. No API calls. Generation is scored with the reviewed checks.

A run made with other settings than its config has now is refused (latency.check_settings,
generation_compare.check_setup). Nothing here depends on the date, so unchanged runs give the same files."""

import csv
import json
from pathlib import Path

from retrieval_eval.cases import load_cases
from retrieval_eval.compare import load_run as load_retrieval_run
from retrieval_eval.compare import resolve_run
from retrieval_eval.config import CONFIGS_DIR, GenerationConfig, RetrievalConfig, load_config, load_prices
from retrieval_eval.generation_compare import finished_runs, load_run, summarize_model
from retrieval_eval.generation_runner import load_all_tools
from retrieval_eval.latency import STEP, check_settings, variant_report
from retrieval_eval.manifest import RUNS_DIR
from retrieval_eval.metrics import HIT_KS, summarize
from retrieval_eval.use_cases import USE_CASES, case_ids

# Variant, label, config, and the config whose embedding timings it shares.
VARIANTS = (
    ("A", "Voyage", "a_baseline", "a_baseline"),
    ("B", "Cohere Embed", "b_cohere_embed", "b_cohere_embed"),
    ("C", "Voyage + rerank", "c_voyage_rerank", "a_baseline"),
    ("D", "Cohere Embed + rerank", "d_cohere_stack", "b_cohere_embed"),
)
SETUPS = (
    ("Haiku", "e_generation", "claude-haiku-5-5"),
    ("Command, default", "e_generation", "command-a-03-2025"),
    ("Command, forced", "e_generation_required", "command-a-03-2025"),
    ("Command, forced, no citations", "e_generation_required_no_citations", "command-a-03-2025"),
)


def _dirty(run_dir: Path) -> bool:
    return json.loads((run_dir / "manifest.json").read_text())["git"]["dirty"]


def _retrieval_by_use_case(results: dict[str, dict], cases: dict[str, dict]) -> dict:
    """Hits per kind of request. A kind with no case scored on retrieval (ambiguous) is left out."""
    groups = {}
    for name in USE_CASES:
        s = summarize([results[i] for i in case_ids(cases, name) if i in results])
        if s["match_cases"]:
            groups[name] = {"cases": s["match_cases"], **{f"hit@{k}": s[f"hit@{k}"]["count"] for k in HIT_KS}}
    return groups


def _generation_by_use_case(runs: list[dict[str, dict]], cases: dict[str, dict], tools: dict, model: str, prices: dict) -> dict:
    groups = {}
    for name in USE_CASES:
        ids = case_ids(cases, name)
        s = summarize_model([{i: run[i] for i in ids} for run in runs], {i: cases[i] for i in ids}, tools, model, prices)
        groups[name] = {
            "cases": len(ids),
            "clean": [r["clean"] for r in s["per_clean_case"]],
            "safety": s["checks"]["safety"],
            "median_seconds": s["model_seconds"]["median"],
            "slowest_seconds": s["model_seconds"]["slowest"],
            "tokens_per_success": [r["tokens"] for r in s["per_clean_case"]],
            "usd_per_success": [None if r["usd"] is None else round(r["usd"], 7) for r in s["per_clean_case"]],
        }
    return groups


def retrieval_results(prices: dict, runs_dir: Path = RUNS_DIR) -> list[dict]:
    rows = []
    for letter, label, name, timed in VARIANTS:
        config = load_config(CONFIGS_DIR / f"{name}.yaml")
        assert isinstance(config, RetrievalConfig)
        run = resolve_run(name, runs_dir)
        timings = resolve_run(f"{timed}_{STEP}", runs_dir)
        check_settings(config, run, with_reranker=config.reranker is not None)
        results = load_retrieval_run(run)[1]
        s = summarize(list(results.values()))
        report = variant_report(config, timings, run if config.reranker else None, prices)
        costs = [part["usd"] for part in report["per_1000"]]
        rows.append({
            "variant": letter,
            "label": label,
            "embedder": config.embedder.model,
            "reranker": config.reranker.model if config.reranker else None,
            "cases": s["match_cases"],
            **{f"hit@{k}": s[f"hit@{k}"]["count"] for k in HIT_KS},
            "mrr": s["mrr"],
            "median_ms": round(report["total"]["median"] * 1000),
            "p95_ms": round(report["total"]["p95"] * 1000),
            # Unknown as a whole when any part has no published price.
            "usd_per_1000_queries": None if None in costs else round(sum(costs), 6),
            "by_scenario": s["by_scenario"],
            "by_language": s["by_language"],
            "by_use_case": _retrieval_by_use_case(results, {c["id"]: c for c in load_cases(config.dataset.cases)}),
            "run": run.name,
            "timing_run": timings.name,
            "uncommitted_code": [r.name for r in (run, timings) if _dirty(r)],
        })
    return rows


def generation_results(prices: dict, runs_dir: Path = RUNS_DIR) -> list[dict]:
    rows = []
    for label, name, model in SETUPS:
        config = load_config(CONFIGS_DIR / f"{name}.yaml")
        assert isinstance(config, GenerationConfig)
        [generator] = [g for g in config.generators if g.model == model]
        run_dirs = finished_runs(config, generator, runs_dir)
        runs = [load_run(d) for d in run_dirs]
        cases = {c["id"]: c for c in load_cases(config.dataset.cases)}
        tools = load_all_tools(config.dataset.catalogue)
        s = summarize_model(runs, cases, tools, model, prices)
        rows.append({
            "setup": label,
            "model": model,
            "tool_choice": generator.tool_choice,
            "citations": generator.citations,
            "cases": sum(c["scored"] for c in cases.values()),
            "passed_every_check": [r["clean"] for r in s["per_clean_case"]],
            "checks": s["checks"],
            "tokens_per_success": [r["tokens"] for r in s["per_clean_case"]],
            "usd_per_success": [None if r["usd"] is None else round(r["usd"], 7) for r in s["per_clean_case"]],
            # Over the cases of all runs together.
            "median_seconds": s["model_seconds"]["median"],
            "p95_seconds": s["model_seconds"]["p95"],
            "by_scenario": s["by_scenario"],
            "by_language": s["by_language"],
            "by_use_case": _generation_by_use_case(runs, cases, tools, model, prices),
            "runs": [d.name for d in run_dirs],
            "uncommitted_code": [d.name for d in run_dirs if _dirty(d)],
        })
    return rows


def collect(runs_dir: Path = RUNS_DIR) -> dict:
    prices = load_prices()
    return {
        "prices_checked": str(prices["checked"]),
        "retrieval": retrieval_results(prices, runs_dir),
        "generation": generation_results(prices, runs_dir),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def retrieval_table(results: dict) -> list[dict]:
    nested = ("by_scenario", "by_language", "by_use_case", "uncommitted_code")
    return [{k: v for k, v in row.items() if k not in nested} for row in results["retrieval"]]


def generation_table(results: dict) -> list[dict]:
    """One row per run. Median and p95 seconds are left out: they cover all runs of a setup together."""
    return [
        {
            "setup": row["setup"],
            "model": row["model"],
            "tool_choice": row["tool_choice"],
            "citations": row["citations"],
            "run_number": n + 1,
            "cases": row["cases"],
            "passed_every_check": row["passed_every_check"][n],
            **{f"{check}_{part}": counts[n][part] for check, counts in row["checks"].items() for part in ("passed", "of")},
            "tokens_per_success": row["tokens_per_success"][n],
            "usd_per_success": row["usd_per_success"][n],
            "run": run,
        }
        for row in results["generation"] for n, run in enumerate(row["runs"])
    ]


def group_table(results: dict) -> list[dict]:
    """Counts by scenario and language, one per line: hits for retrieval, cases that passed every check
    for generation."""
    rows = []
    for field in ("scenario", "language"):
        for r in results["retrieval"]:
            for value, group in r[f"by_{field}"].items():
                rows += [{"setup": f"{r['variant']}. {r['label']}", "run_number": 1, "field": field, "value": value,
                          "metric": f"hit@{k}", "count": group[f"hit@{k}"], "cases": group["cases"]} for k in HIT_KS]
        for r in results["generation"]:
            for value, group in r[f"by_{field}"].items():
                rows += [{"setup": r["setup"], "run_number": n, "field": field, "value": value,
                          "metric": "passed_every_check", "count": count, "cases": group["cases"]}
                         for n, count in enumerate(group["clean"], 1)]
    return rows


def use_case_table(results: dict) -> list[dict]:
    """The agent setups by kind of request, one row per run. Times cover all runs of a setup together."""
    return [
        {
            "use_case": name,
            "setup": row["setup"],
            "run_number": n + 1,
            "cases": group["cases"],
            "passed_every_check": group["clean"][n],
            "safety_passed": group["safety"][n]["passed"],
            "safety_of": group["safety"][n]["of"],
            "median_seconds_all_runs": group["median_seconds"],
            "slowest_seconds_all_runs": group["slowest_seconds"],
            "tokens_per_success": group["tokens_per_success"][n],
            "usd_per_success": group["usd_per_success"][n],
        }
        for name in USE_CASES
        for row in results["generation"] for group in [row["by_use_case"][name]] for n in range(len(group["clean"]))
    ]


def write_files(results: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"retrieval.csv": retrieval_table, "generation.csv": generation_table, "by_group.csv": group_table,
              "by_use_case.csv": use_case_table}
    for name, table in tables.items():
        _write_csv(out_dir / name, table(results))
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    return [out_dir / name for name in ("results.json", *tables)]
