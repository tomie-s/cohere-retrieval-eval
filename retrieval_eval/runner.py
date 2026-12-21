"""Runs one retrieval config end to end: manifest first, then embeddings (cache first), local
search, per-case scores and a summary. Output goes to runs/<run id>/:

    manifest.json   written before any API call (see manifest.py)
    results.jsonl   one line per retrieval case: query, returned tools, scores
    summary.json    hit@1/3/5 with counts, MRR, misses, and the run's API usage
"""

import json
import sys
from pathlib import Path

import httpx

from retrieval_eval.cases import load_cases, query_text
from retrieval_eval.cohere_embed import CohereEmbedder
from retrieval_eval.config import REPO_ROOT, RetrievalConfig
from retrieval_eval.embedding_cache import CachedEmbedder, EmbeddingCache, Seed
from retrieval_eval.interfaces import Embedder
from retrieval_eval.manifest import RUNS_DIR, sha256_file, start_run
from retrieval_eval.metrics import score, summarize
from retrieval_eval.retrieve import rank, search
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


def _start(config: RetrievalConfig, config_path: Path, runs_dir: Path, step: str | None = None) -> tuple[Path, dict]:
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
    run_dir, manifest = _start(config, config_path, runs_dir, step="embed-tools")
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
) -> tuple[Path, dict]:
    if config.reranker is not None:
        # Checked before the run folder exists, so no manifest ever names a reranker that did not run.
        raise NotImplementedError(
            f"{config.name}: reranking is not implemented yet (Task 11, CBO-8), so this run would "
            "silently score the embedding ranking alone"
        )
    run_dir, manifest = _start(config, config_path, runs_dir)

    catalogue = load_catalogue(config.dataset.catalogue)
    cases = [c for c in load_cases(config.dataset.cases) if c["retrieval"] != "skip"]
    with httpx.Client(timeout=60) as client:
        embedder = embedder or cached_embedder(config, client, allow_paid)
        queries = [config.query_prefix + query_text(c) for c in cases]
        query_vectors = embedder.embed(queries, "query")
        tools = tool_vectors(config, embedder, catalogue)

    results = []
    for case, query, vector in zip(cases, queries, query_vectors, strict=True):
        returned = search(rank(vector, tools, catalogue), config.search)
        results.append({
            "id": case["id"],
            "scenario": case.get("scenario"),
            "language": case.get("language"),
            "retrieval": case["retrieval"],
            "query": query,
            "returned": [{"id": h.id, "name": h.name, "similarity": round(h.similarity, 4)} for h in returned],
            "scores": score(case, [h.id for h in returned], catalogue, config.search.threshold is not None),
        })

    summary = summarize(results) | {
        "usage": {"embed_http_requests": embedder.http_requests, "embed_retries": embedder.http_retries, "billed_units": embedder.billed_units},
        "git_dirty": manifest["git"]["dirty"],
    }
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return run_dir, summary
