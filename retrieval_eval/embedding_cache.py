"""Local embedding cache under cache/ (gitignored). One JSON file per provider, model and
dimension, and every key also includes all three, so vectors from different models or sizes
can never be mixed up.

`CachedEmbedder` wraps any Embedder: it serves cached vectors and only calls the provider for
texts it has not seen, and only when paid calls are allowed. Read-only seed lookups (such as
the engine's pinned Voyage query vectors) are checked before the provider is called."""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

from retrieval_eval.config import REPO_ROOT
from retrieval_eval.interfaces import BilledUnits, Embedder, InputType

CACHE_DIR = REPO_ROOT / "cache" / "embeddings"

Seed = Callable[[str, InputType], list[float] | None]


class MissingEmbedding(LookupError):
    pass


class EmbeddingCache:
    def __init__(self, provider: str, model: str, dimension: int, cache_dir: Path = CACHE_DIR):
        self.provider, self.model, self.dimension = provider, model, dimension
        self.path = cache_dir / f"{provider}_{model}_{dimension}.json"
        self.entries: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def key(self, text: str, input_type: InputType) -> str:
        raw = f"{self.provider}|{self.model}|{self.dimension}|{input_type}|{text}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, text: str, input_type: InputType) -> list[float] | None:
        entry = self.entries.get(self.key(text, input_type))
        return entry["embedding"] if entry else None

    def put(self, text: str, input_type: InputType, embedding: list[float], id: str | None = None) -> None:
        """id: what the text describes (a tool id for documents), kept for tracing only."""
        if len(embedding) != self.dimension:
            raise ValueError(f"expected a {self.dimension}-dim vector, got {len(embedding)}")
        entry = {"input_type": input_type, "text": text, "embedding": embedding}
        if id is not None:
            entry["id"] = id
        self.entries[self.key(text, input_type)] = entry

    def save(self) -> None:
        """Keeps entries another run saved in the meantime, and replaces the file in one step, so two
        runs at once cannot leave it half-written."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.entries = json.loads(self.path.read_text()) | self.entries
        lines = [f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in sorted(self.entries.items())]
        partial = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        partial.write_text("{\n" + ",\n".join(lines) + "\n}\n")
        partial.replace(self.path)


class CachedEmbedder:
    def __init__(self, embedder: Embedder, cache: EmbeddingCache, seeds: tuple[Seed, ...] = (), allow_paid: bool = False):
        if (embedder.provider, embedder.model, embedder.dimension) != (cache.provider, cache.model, cache.dimension):
            raise ValueError("cache and embedder disagree on provider, model or dimension")
        self.embedder, self.cache, self.seeds, self.allow_paid = embedder, cache, seeds, allow_paid
        self.billed_units: BilledUnits = {}
        self.http_requests = 0
        self.http_retries = 0

    def _lookup(self, text: str, input_type: InputType) -> list[float] | None:
        cached = self.cache.get(text, input_type)
        if cached is not None:
            return cached
        return next((v for seed in self.seeds if (v := seed(text, input_type)) is not None), None)

    def embed(self, texts: list[str], input_type: InputType, ids: list[str] | None = None) -> list[list[float]]:
        """ids, if given, label each text (tool ids for documents) in the cache file."""
        id_of = dict(zip(texts, ids, strict=True)) if ids is not None else {}
        missing = sorted({t for t in texts if self._lookup(t, input_type) is None})
        if missing:
            if not self.allow_paid:
                raise MissingEmbedding(
                    f"{len(missing)} {input_type} texts have no cached {self.embedder.model} vector. "
                    "Re-run with --allow-paid to embed them."
                )
            result = self.embedder.embed(missing, input_type)
            self.http_requests += result.requests
            self.http_retries += result.retries
            for unit, count in result.billed_units.items():
                self.billed_units[unit] = self.billed_units.get(unit, 0) + count
            for text, vector in zip(missing, result.vectors, strict=True):
                self.cache.put(text, input_type, vector, id_of.get(text))
            self.cache.save()
        return [v for t in texts if (v := self._lookup(t, input_type)) is not None]
