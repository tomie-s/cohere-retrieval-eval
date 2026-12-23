"""Runs one retrieval config end to end: manifest first, then embeddings (cache first), local
search, an optional rerank (cache first), per-case scores and a summary. Output goes to runs/<run id>/:

    manifest.json   written before any API call (see manifest.py)
    results.jsonl   one line per retrieval case: query, returned tools, scores (with a reranker,
                    also the candidates it was given and the original call's duration and units)
    summary.json    hit@1/3/5 with counts, MRR, misses, and the run's API usage
"""

import json
import sys
from pathlib import Path

import httpx

from retrieval_eval.cases import load_cases, query_text
from retrieval_eval.cohere_embed import CohereEmbedder
from retrieval_eval.cohere_rerank import CohereReranker
from retrieval_eval.config import REPO_ROOT, ExperimentConfig, RetrievalConfig
from retrieval_eval.embedding_cache import CachedEmbedder, EmbeddingCache, Seed
from retrieval_eval.interfaces import Embedder
from retrieval_eval.manifest import RUNS_DIR, sha256_file, start_run
from retrieval_eval.metrics import score, summarize
from retrieval_eval.rerank_cache import CachedReranker, RerankCache
from retrieval_eval.retrieve import Hit, apply_canada_filter, rank, search, shortlist
from retrieval_eval.tool_text import TEMPLATES, template_sha256
from retrieval_eval.voyage import (
    ENGINE_MODEL,
    ENGINE_TOOL_VECTORS_CATALOGUE_SHA256,
    ENGINE_TOOL_VECTORS_TEMPLATE_SHA256,
    VoyageEmbedder,
    engine_query_seed,
    engine_tool_vectors,
)

ENGINE_TEMPLATE = "engine-v1.0-buildToolText"


def load_catalogue(path: Path) -> dict[str, dict]:
    """Approved tools only: the engine searches nothing else."""
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {row["id"]: row for row in rows if row["status"] == "approved"}


def make_embedder(config: RetrievalConfig, client: httpx.Client) -> tuple[Embedder, tuple[Seed, ...]]:
    e = config.embedder
    if e.provider == "voyage":
        seeds = (engine_query_seed,) if e.model == ENGINE_MODEL else ()
        return VoyageEmbedder(e.model, e.dimension, client), seeds
    if e.provider == "cohere":
        return CohereEmbedder(e.model, e.dimension), ()
    raise NotImplementedError(f"no embedder for provider {e.provider!r} yet")


def cached_embedder(config: RetrievalConfig, client: httpx.Client, allow_paid: bool) -> CachedEmbedder:
    raw, seeds = make_embedder(config, client)
    e = config.embedder
    return CachedEmbedder(raw, EmbeddingCache(e.provider, e.model, e.dimension), seeds, allow_paid)


def cached_reranker(config: RetrievalConfig, allow_paid: bool) -> CachedReranker | None:
    r = config.reranker
    if r is None:
        return None
    if r.provider != "cohere":
        raise NotImplementedError(f"no reranker for provider {r.provider!r} yet")
    return CachedReranker(CohereReranker(r.model), RerankCache(r.provider, r.model), allow_paid)


def rerank_search(
    config: RetrievalConfig, query: str, ranked: list[Hit], catalogue: dict[str, dict], reranker: CachedReranker
) -> tuple[list[dict], dict]:
    """Shortlists the top N by embedding, reranks them down to top_k on the same text they were
    embedded as, then applies the Canada-only filter. Returns the result rows and the trace."""
    assert config.reranker is not None
    candidates = shortlist(ranked, config.search, config.reranker.candidates)
    trace: dict = {"candidates": [h.id for h in candidates], "rerank_call": None}
    if not candidates:  # everything fell below the similarity threshold
        return [], trace
    documents = [TEMPLATES[config.document_template](catalogue[h.id]) for h in candidates]
    top_k = config.search.top_k
    hits = reranker.rerank(query, documents, top_k, [h.id for h in candidates])
    trace["rerank_call"] = reranker.cache.original_call(query, documents, top_k)
    # index is a position in the list sent, so it is also the tool's embedding rank, less one.
    row_of = {
        candidates[h.index].id: {"embedding_rank": h.index + 1, "rerank_score": round(h.score, 4)} for h in hits
    }
    returned = apply_canada_filter([candidates[h.index] for h in hits], config.search)
    return [hit_row(h) | row_of[h.id] for h in returned], trace


def hit_row(hit: Hit) -> dict:
    return {"id": hit.id, "name": hit.name, "similarity": round(hit.similarity, 4)}


def candidate_recall(results: list[dict], cases: list[dict]) -> dict:
    """Match cases with an ideal tool among the candidates: the most hits a reranker can reach."""
    ideal = {c["id"]: {p["id"] for p in c["ideal"]} for c in cases}
    match = [r for r in results if r["retrieval"] == "match"]
    missed = [r["id"] for r in match if not ideal[r["id"]] & set(r["candidates"])]
    return {"count": len(match) - len(missed), "of": len(match), "missed": missed}


def uses_engine_tool_vectors(config: RetrievalConfig) -> bool:
    """The pinned vectors stand in for embedding only when the model, the template's source
    code and the catalogue file are all exactly what they were embedded from."""
    e = config.embedder
    if (e.provider, e.model, e.dimension, config.document_template) != ("voyage", ENGINE_MODEL, 512, ENGINE_TEMPLATE):
        return False
    return (
        template_sha256(config.document_template) == ENGINE_TOOL_VECTORS_TEMPLATE_SHA256
        and sha256_file(config.dataset.catalogue) == ENGINE_TOOL_VECTORS_CATALOGUE_SHA256
    )


def tool_vectors(config: RetrievalConfig, embedder: CachedEmbedder, catalogue: dict[str, dict]) -> dict[str, list[float]]:
    if uses_engine_tool_vectors(config):
        vectors = engine_tool_vectors()
    else:
        ids = sorted(catalogue)
        texts = [TEMPLATES[config.document_template](catalogue[i]) for i in ids]
        vectors = dict(zip(ids, embedder.embed(texts, "document", ids), strict=True))
    if set(vectors) != set(catalogue):
        raise RuntimeError(f"tool vectors cover {len(vectors)} tools, the catalogue has {len(catalogue)} approved")
    return vectors


def begin(config: ExperimentConfig, config_path: Path, runs_dir: Path, step: str | None = None) -> tuple[Path, dict]:
    run_dir = start_run(config, config_path, runs_dir=runs_dir, step=step)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest["git"]["dirty"]:
        print(
            "WARNING: the git tree has uncommitted changes, so this run is not reproducible from "
            f"{manifest['git']['sha'][:12]}. Do not report its results.",
            file=sys.stderr,
        )
    return run_dir, manifest


def embed_tools(
    config: RetrievalConfig,
    config_path: Path,
    allow_paid: bool = False,
    runs_dir: Path = RUNS_DIR,
    embedder: CachedEmbedder | None = None,
) -> tuple[Path, dict]:
    """Embeds and caches the tool vectors only (no queries, no scoring), so the paid document
    step can run and be checked on its own. Writes runs/<id>_embed-tools/summary.json."""
    run_dir, manifest = begin(config, config_path, runs_dir, step="embed-tools")
    catalogue = load_catalogue(config.dataset.catalogue)
    with httpx.Client(timeout=60) as client:
        embedder = embedder or cached_embedder(config, client, allow_paid)
        vectors = tool_vectors(config, embedder, catalogue)
    dimensions = sorted({len(v) for v in vectors.values()})
    if dimensions != [config.embedder.dimension]:
        raise RuntimeError(f"tool vectors have dimensions {dimensions}, expected {config.embedder.dimension}")
    cache_path = embedder.cache.path
    if cache_path.is_relative_to(REPO_ROOT):
        cache_path = cache_path.relative_to(REPO_ROOT)
    summary = {
        "tools": len(vectors),
        "dimension": config.embedder.dimension,
        "source": "engine pinned vectors" if uses_engine_tool_vectors(config) else str(cache_path),
        "usage": {"embed_http_requests": embedder.http_requests, "embed_retries": embedder.http_retries, "billed_units": embedder.billed_units},
        "git_dirty": manifest["git"]["dirty"],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return run_dir, summary


def run(
    config: RetrievalConfig,
    config_path: Path,
    allow_paid: bool = False,
    runs_dir: Path = RUNS_DIR,
    embedder: CachedEmbedder | None = None,
    reranker: CachedReranker | None = None,
) -> tuple[Path, dict]:
    # Before the run folder exists, so no manifest ever names a reranker that cannot run.
    if config.reranker is not None:
        reranker = reranker or cached_reranker(config, allow_paid)
    run_dir, manifest = begin(config, config_path, runs_dir)

    catalogue = load_catalogue(config.dataset.catalogue)
    cases = [c for c in load_cases(config.dataset.cases) if c["retrieval"] != "skip"]
    with httpx.Client(timeout=60) as client:
        embedder = embedder or cached_embedder(config, client, allow_paid)
        queries = [config.query_prefix + query_text(c) for c in cases]
        query_vectors = embedder.embed(queries, "query")
        tools = tool_vectors(config, embedder, catalogue)

    results = []
    for case, query, vector in zip(cases, queries, query_vectors, strict=True):
        ranked = rank(vector, tools, catalogue)
        if config.reranker is not None and reranker is not None:
            returned, trace = rerank_search(config, query, ranked, catalogue, reranker)
        else:
            returned, trace = [hit_row(h) for h in search(ranked, config.search)], {}
        results.append({
            "id": case["id"],
            "scenario": case.get("scenario"),
            "language": case.get("language"),
            "retrieval": case["retrieval"],
            "query": query,
            "returned": returned,
            "scores": score(case, [h["id"] for h in returned], catalogue, config.search.threshold is not None),
        } | trace)

    summary = summarize(results) | {
        "usage": {"embed_http_requests": embedder.http_requests, "embed_retries": embedder.http_retries, "billed_units": embedder.billed_units},
        "git_dirty": manifest["git"]["dirty"],
    }
    if config.reranker is not None and reranker is not None:
        summary["candidate_recall"] = {"candidates": config.reranker.candidates} | candidate_recall(results, cases)
        summary["usage"] |= {
            "rerank_http_requests": reranker.http_requests,
            "rerank_retries": reranker.http_retries,
            "rerank_billed_units": reranker.billed_units,
        }
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return run_dir, summary
