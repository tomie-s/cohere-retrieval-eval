"""Runs the cases of a generation config through the agent loop, one generator and one repeat per
run folder. Output goes to runs/<UTC time>_<experiment>_<model>_run<n>/:

    manifest.json   written before any API call; names the one model this run used
    results.jsonl   one line per case, written as soon as the case finishes, so a run that stops
                    early keeps what was paid for: response, tool calls, usage, timings and scores
    summary.json    checks passed with counts, failures, tokens and cost

A provider failure that outlasts the retries stops the run: it says nothing about the model. A
model that never reaches a final answer is a result, recorded with the engine's HTTP 502."""

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from retrieval_eval import runner
from retrieval_eval.agent import AgentExhausted, AgentGenerator, ChatModel, SearchTools
from retrieval_eval.cases import load_cases
from retrieval_eval.claude import ClaudeModel
from retrieval_eval.config import GenerationConfig, Model, RetrievalConfig, load_prices
from retrieval_eval.cost import cost_usd
from retrieval_eval.embedding_cache import CachedEmbedder
from retrieval_eval.generation_scores import score, summarize
from retrieval_eval.interfaces import BilledUnits, Generator
from retrieval_eval.manifest import RUNS_DIR
from retrieval_eval.retrieve import rank, search

# PromptTool in the engine's src/lib/prompt.ts: the catalogue fields the model sees, in the order
# searchTools selects them.
PROMPT_FIELDS = ("id", "name", "tagline", "description", "target_situations", "key_features",
                 "experience_level", "pricing_plain", "canadian_available")


def make_chat_model(generator: Model) -> ChatModel:
    if generator.provider == "anthropic":
        return ClaudeModel(generator.model)
    raise NotImplementedError(f"no chat model for provider {generator.provider!r} yet")


def make_search_tools(config: RetrievalConfig, embedder: CachedEmbedder) -> SearchTools:
    """The search_tools tool, running the config's retrieval on the query the model wrote."""
    if config.reranker is not None:
        raise NotImplementedError("the agent's search tool does not rerank yet")
    catalogue = runner.load_catalogue(config.dataset.catalogue)
    vectors = runner.tool_vectors(config, embedder, catalogue)

    def search_tools(query: str) -> list[dict]:
        [vector] = embedder.embed([config.query_prefix + query], "query")
        hits = search(rank(vector, vectors, catalogue), config.search)
        return [{field: catalogue[h.id][field] for field in PROMPT_FIELDS} for h in hits]

    return search_tools


def load_all_tools(path: Path) -> dict[str, dict]:
    """Approved or not. The checks look for any catalogue product named in a response."""
    return {row["id"]: row for row in map(json.loads, path.read_text().splitlines())}


def run_case(case: dict, generator: Generator, catalogue: dict[str, dict]) -> dict:
    try:
        status, g = 200, generator.generate(case["turns"])
    except AgentExhausted as error:
        status, g = 502, error.generation
    response = g.response if status == 200 else None
    usage = {k: v for k, v in asdict(g).items() if k not in ("response", "steps")}
    return {
        "id": case["id"],
        "scenario": case.get("scenario"),
        "language": case.get("language"),
        "status": status,
        "response": response,
        "steps": g.steps,
        "usage": usage,
        "scores": score(case, status, response, catalogue),
    }


def usage_summary(model: str, results: list[dict], prices: dict) -> dict:
    billed: BilledUnits = {}
    for r in results:
        for unit, count in r["usage"]["billed_units"].items():
            billed[unit] = billed.get(unit, 0) + count
    seconds = sorted(r["usage"]["model_seconds"] for r in results)
    cost = cost_usd(model, billed, prices)
    return {
        "model_calls": sum(r["usage"]["model_calls"] for r in results),
        "searches": sum(r["usage"]["searches"] for r in results),
        "http_requests": sum(r["usage"]["requests"] for r in results),
        "retries": sum(r["usage"]["retries"] for r in results),
        "billed_units": billed,
        "cost_usd": round(cost, 4) if cost is not None else None,
        "median_model_seconds": round(seconds[len(seconds) // 2], 2) if seconds else None,
    }


def run(
    config: GenerationConfig,
    config_path: Path,
    generator: Model,
    repeat: int,
    only: set[str] | None = None,
    runs_dir: Path = RUNS_DIR,
    chat_model: ChatModel | None = None,
    embedder: CachedEmbedder | None = None,
    progress: Callable[[str], None] = lambda line: None,
) -> tuple[Path, dict]:
    """Every call to the model is paid. only: run just these case ids (a smoke test)."""
    cases = {c["id"]: c for c in load_cases(config.dataset.cases) if only is None or c["id"] in only}
    if only and (unknown := only - cases.keys()):
        raise ValueError(f"no such cases: {sorted(unknown)}")
    chat_model = chat_model or make_chat_model(generator)  # before the run folder, so none is left behind
    step = f"{generator.model}_run{repeat}" + ("_partial" if only else "")
    run_dir, manifest = runner.begin(replace(config, generators=(generator,)), config_path, runs_dir, step)

    catalogue = load_all_tools(config.dataset.catalogue)
    results = []
    with httpx.Client(timeout=60) as client, (run_dir / "results.jsonl").open("w") as out:
        embedder = embedder or runner.cached_embedder(config.retrieval, client, allow_paid=True)
        agent = AgentGenerator(
            chat_model,
            make_search_tools(config.retrieval, embedder),
            config.system_prompt.read_text(),
            json.loads(config.tool_definitions.read_text()),
        )
        for n, case in enumerate(cases.values(), 1):
            result = run_case(case, agent, catalogue)
            results.append(result)
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            progress(f"{n} of {len(cases)} {case['id']}: {result['usage']['outcome']}")

    summary = summarize({r["id"]: r["scores"] for r in results}, cases) | {
        "usage": usage_summary(generator.model, results, load_prices()) | {
            "embed_http_requests": embedder.http_requests,
            "embed_billed_units": embedder.billed_units,
        },
        "git_dirty": manifest["git"]["dirty"],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return run_dir, summary
