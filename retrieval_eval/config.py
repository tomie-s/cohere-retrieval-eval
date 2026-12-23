"""Loads one experiment config (configs/*.yaml) and rejects anything malformed before a run
starts, so a typo cannot cost a paid run. The format is documented in configs/README.md."""

from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path

import yaml

from retrieval_eval.cases import CaseError, load_cases
from retrieval_eval.tool_text import TEMPLATES

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
PRICES_PATH = CONFIGS_DIR / "prices.yaml"

PROVIDERS = {"voyage", "cohere", "anthropic"}
# The one value each option can take besides the API's default. REQUIRED: every reply must be a tool
# call. OFF: no citations, whose markup otherwise ends up inside tool calls.
COHERE_OPTIONS = {"tool_choice": "REQUIRED", "citations": "OFF"}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Dataset:
    version: str  # label from data/README.md, e.g. "engine-v1.0"
    cases: Path
    catalogue: Path


@dataclass(frozen=True)
class Model:
    provider: str
    model: str


@dataclass(frozen=True)
class EmbedderConfig(Model):
    dimension: int


@dataclass(frozen=True)
class RerankerConfig(Model):
    candidates: int  # how many embedding results are passed to the reranker


@dataclass(frozen=True)
class GeneratorConfig(Model):
    """The options are Cohere's, see COHERE_OPTIONS."""

    tool_choice: str | None = None
    citations: str | None = None


@dataclass(frozen=True)
class Search:
    top_k: int
    threshold: float | None  # minimum similarity; None ranks without a cutoff
    canada_filter: bool  # the engine's rule: drop non-Canadian tools if any Canadian one is returned


@dataclass(frozen=True)
class RetrievalConfig:
    name: str
    description: str
    dataset: Dataset
    query_prefix: str
    document_template: str
    embedder: EmbedderConfig
    reranker: RerankerConfig | None
    search: Search


@dataclass(frozen=True)
class GenerationConfig:
    name: str
    description: str
    dataset: Dataset
    retrieval: RetrievalConfig  # the config behind the agent's search tool, loaded and checked
    generators: tuple[GeneratorConfig, ...]
    runs: int
    system_prompt: Path
    tool_definitions: Path  # JSON, in the engine's format

    @property
    def prompt_files(self) -> tuple[Path, ...]:
        """Everything the model is told besides the conversation, hashed into the manifest."""
        return (self.system_prompt, self.tool_definitions)


ExperimentConfig = RetrievalConfig | GenerationConfig


def _take(raw: dict, keys: set[str], where: str) -> dict:
    """The mapping must have exactly these keys: a missing or misspelled key is an error."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(raw).__name__}")
    if missing := keys - raw.keys():
        raise ConfigError(f"{where}: missing {sorted(missing)}")
    if extra := raw.keys() - keys:
        raise ConfigError(f"{where}: unknown {sorted(extra)}")
    return raw


def _model(raw: dict, where: str, extra: Set[str] = frozenset()) -> dict:
    raw = _take(raw, {"provider", "model"} | extra, where)
    if raw["provider"] not in PROVIDERS:
        raise ConfigError(f"{where}: provider must be one of {sorted(PROVIDERS)}")
    return raw


def _generator(raw: dict, where: str) -> GeneratorConfig:
    """The Cohere options may be left out: the API's defaults then apply, as they do for Claude."""
    options = raw.keys() & COHERE_OPTIONS.keys() if isinstance(raw, dict) else set()
    raw = _model(raw, where, options)
    for option in sorted(options):
        if raw["provider"] != "cohere" or raw[option] != COHERE_OPTIONS[option]:
            raise ConfigError(f"{where}.{option}: only {COHERE_OPTIONS[option]!r} is supported, and only for cohere")
    return GeneratorConfig(**raw)


def _positive_int(value, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(f"{where}: must be a positive integer, got {value!r}")
    return value


def _dataset(raw: dict, where: str) -> Dataset:
    raw = _take(raw, {"version", "cases", "catalogue"}, where)
    paths = {key: REPO_ROOT / raw[key] for key in ("cases", "catalogue")}
    for key, path in paths.items():
        if not path.is_file():
            raise ConfigError(f"{where}.{key}: {raw[key]} does not exist")
    try:
        load_cases(paths["cases"])
    except CaseError as error:
        raise ConfigError(f"{where}.cases: {error}") from error
    return Dataset(version=str(raw["version"]), **paths)


def _retrieval(raw: dict, where: str) -> RetrievalConfig:
    keys = {"name", "description", "kind", "dataset", "query_prefix", "document_template",
            "embedder", "reranker", "search"}
    raw = _take(raw, keys, where)

    embedder = _model(raw["embedder"], f"{where}.embedder", {"dimension"})
    _positive_int(embedder["dimension"], f"{where}.embedder.dimension")

    search = _take(raw["search"], {"top_k", "threshold", "canada_filter"}, f"{where}.search")
    top_k = _positive_int(search["top_k"], f"{where}.search.top_k")
    threshold = search["threshold"]
    if threshold is not None and not (isinstance(threshold, (int, float)) and -1 <= threshold <= 1):
        raise ConfigError(f"{where}.search.threshold: must be null or a similarity in [-1, 1]")
    if not isinstance(search["canada_filter"], bool):
        raise ConfigError(f"{where}.search.canada_filter: must be true or false")

    if raw["document_template"] not in TEMPLATES:
        raise ConfigError(f"{where}.document_template: must be one of {sorted(TEMPLATES)}")

    reranker = None
    if raw["reranker"] is not None:
        r = _model(raw["reranker"], f"{where}.reranker", {"candidates"})
        candidates = _positive_int(r["candidates"], f"{where}.reranker.candidates")
        if candidates < top_k:
            raise ConfigError(f"{where}.reranker.candidates: must be at least search.top_k ({top_k})")
        reranker = RerankerConfig(provider=r["provider"], model=r["model"], candidates=candidates)

    return RetrievalConfig(
        name=raw["name"],
        description=raw["description"],
        dataset=_dataset(raw["dataset"], f"{where}.dataset"),
        query_prefix=raw["query_prefix"],
        document_template=raw["document_template"],
        embedder=EmbedderConfig(**embedder),
        reranker=reranker,
        search=Search(top_k=top_k, threshold=threshold, canada_filter=search["canada_filter"]),
    )


def _retrieval_dependency(name, where: str) -> RetrievalConfig:
    """Loads the retrieval config a generation config names. The kind is checked before the
    file is loaded, so a generation config (including the one naming it) is never followed."""
    path = CONFIGS_DIR / f"{name}.yaml"
    if not isinstance(name, str) or not path.is_file():
        raise ConfigError(f"{where}: no config named {name!r} in configs/")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or raw.get("kind") != "retrieval":
        raise ConfigError(f"{where}: {name!r} is not a retrieval config")
    try:
        config = load_config(path)
    except ConfigError as error:
        raise ConfigError(f"{where}: {error}") from error
    assert isinstance(config, RetrievalConfig)  # kind checked above
    return config


def _generation(raw: dict, where: str) -> GenerationConfig:
    keys = {"name", "description", "kind", "dataset", "retrieval", "generators", "runs", "prompt_files"}
    raw = _take(raw, keys, where)
    retrieval = _retrieval_dependency(raw["retrieval"], f"{where}.retrieval")
    dataset = _dataset(raw["dataset"], f"{where}.dataset")
    if retrieval.dataset.catalogue != dataset.catalogue:  # answers are scored against what was searched
        raise ConfigError(f"{where}.dataset.catalogue: must be the catalogue {raw['retrieval']} searches")
    if not raw["generators"]:
        raise ConfigError(f"{where}.generators: needs at least one generator")
    generators = tuple(
        _generator(g, f"{where}.generators[{i}]") for i, g in enumerate(raw["generators"])
    )
    if len({g.model for g in generators}) < len(generators):  # runs are found by config and model
        raise ConfigError(f"{where}.generators: a model can appear once; put other options in another config")
    prompt_files = _take(raw["prompt_files"], {"system_prompt", "tool_definitions"}, f"{where}.prompt_files")
    prompt_paths = {key: REPO_ROOT / path for key, path in prompt_files.items()}
    for key, path in prompt_paths.items():
        if not path.is_file():
            raise ConfigError(f"{where}.prompt_files.{key}: {path.relative_to(REPO_ROOT)} does not exist")
    return GenerationConfig(
        name=raw["name"],
        description=raw["description"],
        dataset=dataset,
        retrieval=retrieval,
        generators=generators,
        runs=_positive_int(raw["runs"], f"{where}.runs"),
        **prompt_paths,
    )


def load_config(path: Path | str) -> ExperimentConfig:
    path = Path(path)
    where = path.name
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or raw.get("kind") not in {"retrieval", "generation"}:
        raise ConfigError(f"{where}: kind must be 'retrieval' or 'generation'")
    if raw.get("name") != path.stem:
        raise ConfigError(f"{where}: name must match the file name ({path.stem!r})")
    return _retrieval(raw, where) if raw["kind"] == "retrieval" else _generation(raw, where)


def load_prices(path: Path = PRICES_PATH) -> dict:
    """The price table, copied whole into every manifest. Rejects a malformed entry, so a typo
    cannot turn into a wrong cost. A usd of null means the price is not published."""
    where = path.name
    prices = _take(yaml.safe_load(path.read_text()), {"checked", "models"}, where)
    if not isinstance(prices["models"], dict):
        raise ConfigError(f"{where}.models: expected a mapping")
    for model, entry in prices["models"].items():
        at = f"{where}.models.{model}"
        if not isinstance(entry, dict) or not entry.get("source"):
            raise ConfigError(f"{at}: needs a source")
        _take(entry, {"source", "units"} | (entry.keys() & {"note"}), at)
        if not isinstance(entry["units"], dict) or not entry["units"]:
            raise ConfigError(f"{at}.units: needs at least one billed unit")
        for unit, price in entry["units"].items():
            _take(price, {"usd", "per"}, f"{at}.units.{unit}")
            _positive_int(price["per"], f"{at}.units.{unit}.per")
            usd = price["usd"]
            if usd is not None and (isinstance(usd, bool) or not isinstance(usd, (int, float)) or usd < 0):
                raise ConfigError(f"{at}.units.{unit}.usd: must be null or a number of at least 0, got {usd!r}")
    return prices
