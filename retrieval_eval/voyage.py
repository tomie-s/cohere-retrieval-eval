"""Voyage AI embedder (variant A and C candidates), plus read access to the engine's pinned
voyage-3-lite vectors in data/, which spare paid calls for every text the engine embedded."""

import hashlib
import json
import os
from functools import cache
from pathlib import Path

import httpx

from retrieval_eval.config import REPO_ROOT
from retrieval_eval.http import RequestCount, post_json
from retrieval_eval.interfaces import Embeddings, InputType

VOYAGE_URL = "https://api.voyageai.com/v1/embeddings"
ENGINE_MODEL = "voyage-3-lite"
ENGINE_QUERY_VECTORS = REPO_ROOT / "data" / "voyage_query_vectors.json"
ENGINE_TOOL_VECTORS = REPO_ROOT / "data" / "voyage_tool_vectors.json"
BATCH_SIZE = 128  # Voyage's per-request input limit

# What the pinned tool vectors were embedded from: the engine-v1.0-buildToolText source
# (tool_text.template_sha256) applied to data/catalogue.jsonl. They are reused only while
# both still match; any edit to either means the vectors no longer describe the text.
ENGINE_TOOL_VECTORS_TEMPLATE_SHA256 = "0e252c7739b062bc7b5152aef4cc6b31b5c03a04a11e2325a301c46f3a08bf58"
ENGINE_TOOL_VECTORS_CATALOGUE_SHA256 = "ac0223a1668be43eaac533ae53643d1d7ba1ae2fb4ae46e3e85e3486208ad3ae"


class VoyageEmbedder:
    provider = "voyage"

    def __init__(self, model: str, dimension: int, client: httpx.Client, api_key: str | None = None):
        self.model, self.dimension, self.client = model, dimension, client
        self._api_key = api_key

    def embed(self, texts: list[str], input_type: InputType) -> Embeddings:
        api_key = self._api_key or os.environ.get("VOYAGE_API_KEY")
        if not api_key:
            raise RuntimeError("VOYAGE_API_KEY is not set in .env")
        vectors: list[list[float]] = []
        tokens = 0
        count = RequestCount()
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            body = post_json(
                self.client,
                VOYAGE_URL,
                {"input": batch, "model": self.model, "input_type": input_type},
                {"Authorization": f"Bearer {api_key}"},
                "Voyage AI",
                count=count,
            )
            data = sorted(body["data"], key=lambda item: item["index"])
            if len(data) != len(batch):
                raise RuntimeError(f"Voyage AI returned {len(data)} vectors for {len(batch)} texts")
            vectors += [item["embedding"] for item in data]
            tokens += body.get("usage", {}).get("total_tokens", 0)
        for vector in vectors:
            if len(vector) != self.dimension:
                raise RuntimeError(f"Voyage AI returned a {len(vector)}-dim vector, expected {self.dimension}")
        return Embeddings(vectors=vectors, billed_units={"input_tokens": tokens}, requests=count.n, retries=count.retries,
                          seconds=count.seconds)


@cache
def _engine_queries(path: Path = ENGINE_QUERY_VECTORS) -> dict[str, dict]:
    return json.loads(path.read_text())


def engine_query_seed(text: str, input_type: InputType) -> list[float] | None:
    """The engine's cached query vectors, keyed sha256("voyage-3-lite|query|" + text)."""
    if input_type != "query":
        return None
    key = hashlib.sha256(f"{ENGINE_MODEL}|query|{text}".encode()).hexdigest()
    entry = _engine_queries().get(key)
    return entry["embedding"] if entry else None


def engine_tool_vectors(path: Path = ENGINE_TOOL_VECTORS) -> dict[str, list[float]]:
    """The engine's stored voyage-3-lite document vectors, keyed by tool id."""
    return json.loads(path.read_text())
