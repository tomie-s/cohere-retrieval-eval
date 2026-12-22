"""Local search over the catalogue, in the same order as the engine: cosine similarity, the
optional similarity threshold, top k, then the Canada-only filter (match_financial_tools
followed by searchTools in src/lib/search.ts). The filter runs after the cut, so a query can
return fewer than k tools, exactly as in production. With a reranker, the shortlist is longer
and the reranker picks the top k from it; the filter still runs last.

Adapted from cosine and local_search in the engine's evals/harness/whatif.py (v1.0), with
the threshold made optional and ties broken by id."""

import math
from dataclasses import dataclass

from retrieval_eval.config import Search


@dataclass(frozen=True)
class Hit:
    id: str
    name: str
    similarity: float
    canadian_available: bool


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def rank(query: list[float], tool_vectors: dict[str, list[float]], catalogue: dict[str, dict]) -> list[Hit]:
    """Every tool, best first. Ties are broken by tool id so runs are deterministic."""
    hits = [
        Hit(tid, catalogue[tid]["name"], cosine(query, vector), catalogue[tid]["canadian_available"])
        for tid, vector in tool_vectors.items()
    ]
    return sorted(hits, key=lambda h: (-h.similarity, h.id))


def shortlist(ranked: list[Hit], settings: Search, n: int) -> list[Hit]:
    if settings.threshold is not None:
        ranked = [h for h in ranked if h.similarity >= settings.threshold]
    return ranked[:n]


def apply_canada_filter(top: list[Hit], settings: Search) -> list[Hit]:
    if settings.canada_filter:
        return [h for h in top if h.canadian_available] or top
    return top


def search(ranked: list[Hit], settings: Search) -> list[Hit]:
    return apply_canada_filter(shortlist(ranked, settings, settings.top_k), settings)
