"""Per-query latency and billed units of a retrieval variant.

`measure_queries` embeds every query on its own, straight from the provider (the vector cache is
neither read nor written for queries), and times the request and the local search after it. The
first request opens the connection, so one unrecorded warm-up request goes first. Rerank times
are not measured here: every rerank result keeps the duration of its original call.

`variant_report` pairs the two by case. Embedding and rerank were timed on different occasions,
so the totals are estimates."""

import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import httpx

from retrieval_eval.cases import load_cases, query_text
from retrieval_eval.config import RetrievalConfig
from retrieval_eval.cost import cost_usd
from retrieval_eval.interfaces import BilledUnits, Embedder
from retrieval_eval.manifest import RUNS_DIR, dataset, models, prompt_hash, start_run
from retrieval_eval.retrieve import rank, search
from retrieval_eval.runner import cached_embedder, load_catalogue, make_embedder, tool_vectors

STEP = "query-latency"
WARM_UP = "warm-up"


class LatencyError(ValueError):
    pass


def measure_queries(
    config: RetrievalConfig,
    config_path: Path,
    allow_paid: bool = False,
    runs_dir: Path = RUNS_DIR,
    embedder: Embedder | None = None,
) -> Path:
    if not allow_paid:
        raise LatencyError("measuring latency calls the provider once per query. Re-run with --allow-paid.")
    if config.reranker is not None:
        raise LatencyError(f"{config.name} has a reranker. Measure its embedder's own config instead.")
    catalogue = load_catalogue(config.dataset.catalogue)
    cases = [c for c in load_cases(config.dataset.cases) if c["retrieval"] != "skip"]
    with httpx.Client(timeout=60) as client:
        # Tool vectors come from the cache only, so the queries are the only paid calls.
        tools = tool_vectors(config, cached_embedder(config, client, allow_paid=False), catalogue)
        embedder = embedder or make_embedder(config, client)[0]
        run_dir = start_run(config, config_path, runs_dir=runs_dir, step=STEP)
        embedder.embed([WARM_UP], "query")
        # Renamed only once every query has succeeded: a run folder with a results.jsonl counts as
        # complete, so an interrupted run must never have one.
        partial = run_dir / "results.partial.jsonl"
        with partial.open("w") as out:
            for case in cases:
                query = config.query_prefix + query_text(case)
                embedded = embedder.embed([query], "query")
                start = time.perf_counter()
                search(rank(embedded.vectors[0], tools, catalogue), config.search)
                out.write(json.dumps({
                    "id": case["id"],
                    "query": query,
                    "embed_seconds": embedded.seconds,
                    "search_seconds": time.perf_counter() - start,
                    "billed_units": embedded.billed_units,
                    "retries": embedded.retries,
                }, ensure_ascii=False) + "\n")
        partial.rename(run_dir / "results.jsonl")
    return run_dir


def _rows(run_dir: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, (run_dir / "results.jsonl").read_text().splitlines())}


def percentile(values: list[float], p: float) -> float:
    """Nearest rank: always one of the measured values."""
    return sorted(values)[math.ceil(p / 100 * len(values)) - 1]


def spread(values: list[float]) -> dict:
    return {"median": statistics.median(values), "p95": percentile(values, 95), "max": max(values)}


def _add(total: BilledUnits, units: BilledUnits) -> None:
    for unit, n in units.items():
        total[unit] = total.get(unit, 0) + n


def _check_settings(config: RetrievalConfig, run_dir: Path, with_reranker: bool) -> None:
    """Timings count only for the settings they were measured with, so everything the run's
    manifest records about them has to match the config being reported."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    n_models = 2 if with_reranker else 1  # embedder first, then the reranker
    checks = {
        "models": (manifest["models"][:n_models], models(config)[:n_models]),
        "query prefix or tool template": (manifest["prompt"], prompt_hash(config)),
        "dataset": (manifest["dataset"], dataset(config)),
        "search settings": (manifest["config"]["contents"]["search"], asdict(config.search)),
    }
    if different := [name for name, (recorded, wanted) in checks.items() if recorded != wanted]:
        raise LatencyError(f"{run_dir.name} was measured with different {', '.join(different)} than {config.name}")


def variant_report(config: RetrievalConfig, latency_run: Path, rerank_run: Path | None, prices: dict) -> dict:
    """Latency per query, and billed units and cost per 1,000 queries. rerank_run is the
    variant's own run, needed only when it has a reranker."""
    if (config.reranker is None) != (rerank_run is None):
        raise LatencyError(f"{config.name}: a rerank run is needed exactly when there is a reranker")
    _check_settings(config, latency_run, with_reranker=False)
    if rerank_run:
        _check_settings(config, rerank_run, with_reranker=True)
    embed = _rows(latency_run)
    rerank = _rows(rerank_run) if rerank_run else {}
    if rerank_run and {i: r["query"] for i, r in embed.items()} != {i: r["query"] for i, r in rerank.items()}:
        raise LatencyError(f"{latency_run.name} and {rerank_run.name} did not run the same queries")

    totals, embed_units, rerank_units = [], {}, {}
    for case_id, row in embed.items():
        seconds = row["embed_seconds"] + row["search_seconds"]
        _add(embed_units, row["billed_units"])
        if rerank:
            call = rerank[case_id]["rerank_call"]
            if call is None or call["seconds"] is None or call["billed_units"] is None:
                raise LatencyError(f"{rerank_run and rerank_run.name}: {case_id} has no recorded rerank call")
            seconds += call["seconds"]
            _add(rerank_units, call["billed_units"])
        totals.append(seconds)

    def per_1000(model: str, units: BilledUnits) -> dict:
        usd = cost_usd(model, units, prices)
        return {"model": model, "units": {u: n / len(embed) * 1000 for u, n in units.items()},
                "usd": None if usd is None else usd / len(embed) * 1000}

    return {
        "experiment": config.name,
        "queries": len(embed),
        "embed": spread([r["embed_seconds"] for r in embed.values()]),
        "search": spread([r["search_seconds"] for r in embed.values()]),
        "rerank": spread([r["rerank_call"]["seconds"] for r in rerank.values()]) if rerank else None,
        "total": spread(totals),
        "per_1000": [per_1000(config.embedder.model, embed_units)]
        + ([per_1000(config.reranker.model, rerank_units)] if config.reranker else []),
        "embed_retries": sum(r["retries"] for r in embed.values()),
    }
