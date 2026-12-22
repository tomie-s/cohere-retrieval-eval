"""Local rerank cache under cache/rerank/ (gitignored), one JSON file per provider and model.
A key covers everything that decides the answer: provider, model, query, the exact candidate
list in order, and top_n. A different N or candidate order is a different key. Each entry also
keeps the original call's duration and billed units, which a rerun from the cache cannot measure.

`CachedReranker` wraps any Reranker: it serves cached results and only calls the provider
for a new key, and only when paid calls are allowed."""

import hashlib
import json
from pathlib import Path

from retrieval_eval.config import REPO_ROOT
from retrieval_eval.interfaces import BilledUnits, Reranked, Reranker, RerankHit

CACHE_DIR = REPO_ROOT / "cache" / "rerank"


class MissingRerank(LookupError):
    pass


class RerankCache:
    def __init__(self, provider: str, model: str, cache_dir: Path = CACHE_DIR):
        self.provider, self.model = provider, model
        self.path = cache_dir / f"{provider}_{model}.json"
        self.entries: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def key(self, query: str, documents: list[str], top_n: int) -> str:
        raw = json.dumps([self.provider, self.model, query, documents, top_n], ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, query: str, documents: list[str], top_n: int) -> list[RerankHit] | None:
        entry = self.entries.get(self.key(query, documents, top_n))
        return [RerankHit(**h) for h in entry["hits"]] if entry else None

    def original_call(self, query: str, documents: list[str], top_n: int) -> dict:
        """Duration and billed units of the API call that produced a cached result. None means
        unknown (an entry saved before these were recorded), never zero."""
        entry = self.entries[self.key(query, documents, top_n)]
        return {"seconds": entry.get("seconds"), "billed_units": entry.get("billed_units")}

    def put(self, query: str, documents: list[str], top_n: int, result: Reranked, ids: list[str] | None = None) -> None:
        """ids: what each document is (tool ids), kept for tracing only."""
        entry: dict = {
            "query": query,
            "top_n": top_n,
            "documents_sha256": hashlib.sha256(json.dumps(documents, ensure_ascii=False).encode()).hexdigest(),
            "hits": [{"index": h.index, "score": h.score} for h in result.hits],
            "seconds": result.seconds,
            "billed_units": result.billed_units,
        }
        if ids is not None:
            entry["ids"] = ids
        self.entries[self.key(query, documents, top_n)] = entry

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in sorted(self.entries.items())]
        self.path.write_text("{\n" + ",\n".join(lines) + "\n}\n")


class CachedReranker:
    def __init__(self, reranker: Reranker, cache: RerankCache, allow_paid: bool = False):
        if (reranker.provider, reranker.model) != (cache.provider, cache.model):
            raise ValueError("cache and reranker disagree on provider or model")
        self.reranker, self.cache, self.allow_paid = reranker, cache, allow_paid
        self.billed_units: BilledUnits = {}
        self.http_requests = 0
        self.http_retries = 0

    def rerank(self, query: str, documents: list[str], top_n: int, ids: list[str] | None = None) -> list[RerankHit]:
        cached = self.cache.get(query, documents, top_n)
        if cached is not None:
            return cached
        if not self.allow_paid:
            raise MissingRerank(
                f"no cached {self.reranker.model} result for this query and candidate list. "
                "Re-run with --allow-paid to rerank it."
            )
        result: Reranked = self.reranker.rerank(query, documents, top_n)
        self.http_requests += result.requests
        self.http_retries += result.retries
        for unit, n in result.billed_units.items():
            self.billed_units[unit] = self.billed_units.get(unit, 0) + n
        self.cache.put(query, documents, top_n, result, ids)
        self.cache.save()  # saved per call, so an interrupted run keeps what it paid for
        return result.hits
