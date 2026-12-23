"""The three provider interfaces. Every model in the eval sits behind one of them, so the
harness never calls a provider SDK directly and a new provider needs no harness change.

Each call returns what it produced plus `billed_units`: the provider's own usage counts
(for example {"input_tokens": 812} or {"search_units": 1}). Cost is computed later from
these counts and the price table, so a price change never needs a rerun.
"""

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

# Asymmetric embedding: tools are embedded as documents, user requests as queries.
InputType = Literal["query", "document"]

BilledUnits = dict[str, int]


@dataclass(frozen=True)
class Embeddings:
    vectors: list[list[float]]  # one vector per input text, in input order
    billed_units: BilledUnits = field(default_factory=dict)
    requests: int = 1  # HTTP requests sent, retries included (large inputs are batched)
    retries: int = 0  # how many of those requests were retries
    seconds: float | None = None  # time in the successful requests, without backoff waits


@dataclass(frozen=True)
class RerankHit:
    index: int  # position of the document in the list passed to rerank()
    score: float  # the reranker's relevance score, higher is more relevant


@dataclass(frozen=True)
class Reranked:
    hits: list[RerankHit]  # best first
    billed_units: BilledUnits = field(default_factory=dict)
    requests: int = 1  # HTTP requests sent, retries included
    retries: int = 0
    seconds: float | None = None  # duration of the successful request, without pacing or backoff waits


@dataclass(frozen=True)
class Generation:
    # Same shape as the engine's POST /recommend response (type "recommendation" or
    # "clarification"), so the engine's checks can score it unchanged.
    response: dict
    billed_units: BilledUnits = field(default_factory=dict)
    model_calls: int = 1  # an agent run can call the model several times
    outcome: str = ""  # the response type, or how the run ended: fallback, refusal, agent_exhausted
    searches: int = 0
    requests: int = 1  # HTTP requests to the model, retries included
    retries: int = 0
    model_seconds: float = 0.0  # time in the successful model requests, without backoff waits
    search_seconds: float = 0.0  # local search, plus embedding the query when it is not cached
    steps: list[dict] = field(default_factory=list)  # each tool call, with results or the rejection


@runtime_checkable
class Embedder(Protocol):
    provider: str
    model: str
    dimension: int

    def embed(self, texts: list[str], input_type: InputType) -> Embeddings: ...


@runtime_checkable
class Reranker(Protocol):
    provider: str
    model: str

    def rerank(self, query: str, documents: list[str], top_n: int) -> Reranked: ...


@runtime_checkable
class Generator(Protocol):
    provider: str
    model: str

    def generate(self, turns: list[dict]) -> Generation: ...
