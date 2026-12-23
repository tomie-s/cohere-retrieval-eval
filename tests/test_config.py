from dataclasses import replace
from pathlib import Path

import pytest
import yaml

import retrieval_eval.config as config_module
from retrieval_eval.config import (
    CONFIGS_DIR,
    ConfigError,
    GenerationConfig,
    RetrievalConfig,
    load_config,
    load_prices,
)

EXPERIMENTS = sorted(p for p in CONFIGS_DIR.glob("*.yaml") if p.name != "prices.yaml")


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_every_config_loads(path):
    config = load_config(path)
    assert config.name == path.stem


def test_one_config_per_variant():
    assert {p.stem[0] for p in EXPERIMENTS} == set("abcde")


def _retrieval(name: str) -> RetrievalConfig:
    config = load_config(CONFIGS_DIR / f"{name}.yaml")
    assert isinstance(config, RetrievalConfig)
    return config


def test_variants_differ_only_where_intended():
    a, b, c, d = (_retrieval(n) for n in ("a_baseline", "b_cohere_embed", "c_voyage_rerank", "d_cohere_stack"))
    # Same queries, prompts and search settings everywhere; only the models change.
    for x in (b, c, d):
        assert (x.dataset, x.query_prefix, x.document_template, x.search) == (
            a.dataset, a.query_prefix, a.document_template, a.search)
    assert a.embedder == c.embedder and b.embedder == d.embedder
    assert a.reranker is None and b.reranker is None
    assert c.reranker == d.reranker


@pytest.mark.parametrize("variant", ["c_voyage_rerank", "d_cohere_stack"])
@pytest.mark.parametrize("n", [10, 30])
def test_sensitivity_configs_change_only_n(variant, n):
    base, other = _retrieval(variant), _retrieval(f"{variant}_n{n}")
    assert base.reranker is not None and base.reranker.candidates == 20
    assert other == replace(base, name=other.name, description=other.description,
                            reranker=replace(base.reranker, candidates=n))


def test_engine_parity_matches_engine_settings():
    config = _retrieval("a_engine_parity")
    assert config.query_prefix == "Canadian financial product discovery request: "
    assert (config.search.threshold, config.search.top_k, config.search.canada_filter) == (0.45, 5, True)
    assert (config.embedder.model, config.embedder.dimension) == ("voyage-3-lite", 512)


def test_generation_config():
    config = load_config(CONFIGS_DIR / "e_generation.yaml")
    assert isinstance(config, GenerationConfig)
    assert [g.model for g in config.generators] == ["claude-haiku-5-5", "command-a-03-2025"]
    assert config.retrieval == _retrieval("a_engine_parity")


def test_parity_config_changes_only_the_dataset_and_models():
    parity, main = (load_config(CONFIGS_DIR / f"{n}.yaml") for n in ("e_engine_parity", "e_generation"))
    assert isinstance(parity, GenerationConfig) and isinstance(main, GenerationConfig)
    assert parity.dataset.version == "engine-v1.0"
    assert parity.generators == main.generators[:1]
    assert (parity.retrieval, parity.prompt_files, parity.runs) == (main.retrieval, main.prompt_files, main.runs)


def test_the_required_config_changes_only_the_tool_choice():
    base, forced = (load_config(CONFIGS_DIR / f"{n}.yaml") for n in ("e_generation", "e_generation_required"))
    assert isinstance(base, GenerationConfig) and isinstance(forced, GenerationConfig)
    assert (forced.dataset, forced.retrieval, forced.prompt_files) == (base.dataset, base.retrieval, base.prompt_files)
    assert [g.tool_choice for g in base.generators] == [None, None]
    assert forced.generators == (replace(base.generators[1], tool_choice="REQUIRED"),)


def test_the_no_citations_config_changes_only_the_citations():
    forced, off = (load_config(CONFIGS_DIR / f"e_generation_required{s}.yaml") for s in ("", "_no_citations"))
    assert isinstance(forced, GenerationConfig) and isinstance(off, GenerationConfig)
    assert replace(off, name=forced.name, description=forced.description, generators=forced.generators) == forced
    assert off.generators == (replace(forced.generators[0], citations="OFF"),)


@pytest.mark.parametrize("provider, option, value", [
    ("anthropic", "tool_choice", "REQUIRED"), ("cohere", "tool_choice", "required"), ("cohere", "tool_choice", None),
    ("anthropic", "citations", "OFF"), ("cohere", "citations", False),  # a bare OFF in YAML
])
def test_unsupported_cohere_options_rejected(tmp_path, provider, option, value):
    raw = yaml.safe_load((CONFIGS_DIR / "e_generation.yaml").read_text())
    raw["generators"] = [{"provider": provider, "model": "m", option: value}]
    path = tmp_path / "e_generation.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=option):
        load_config(path)


def test_a_model_appears_once_per_config(tmp_path):
    raw = yaml.safe_load((CONFIGS_DIR / "e_generation.yaml").read_text())
    raw["generators"].append(raw["generators"][1] | {"tool_choice": "REQUIRED"})
    path = tmp_path / "e_generation.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="a model can appear once"):
        load_config(path)


def test_the_agent_must_search_the_catalogue_it_is_scored_on(tmp_path):
    raw = yaml.safe_load((CONFIGS_DIR / "e_generation.yaml").read_text())
    raw["dataset"]["catalogue"] = "data/cases_v1.jsonl"  # any other existing file
    path = tmp_path / "e_generation.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="must be the catalogue a_engine_parity searches"):
        load_config(path)


def test_prompt_files_must_exist(tmp_path):
    raw = _generation_raw("a_engine_parity")
    raw["prompt_files"]["system_prompt"] = "prompts/nope.txt"
    with pytest.raises(ConfigError, match=r"system_prompt: prompts/nope\.txt does not exist"):
        load_config(_write(tmp_path, raw, name="e_generation"))


def _generation_raw(retrieval) -> dict:
    return yaml.safe_load((CONFIGS_DIR / "e_generation.yaml").read_text()) | {"retrieval": retrieval}


@pytest.mark.parametrize("target, error", [
    ("prices", "not a retrieval config"),        # exists, but is not an experiment
    ("e_generation", "not a retrieval config"),  # names itself: must fail, not recurse
    ("nope", "no config named"),
    (["a_baseline"], "no config named"),
])
def test_generation_needs_a_retrieval_config(tmp_path, target, error):
    with pytest.raises(ConfigError, match=error):
        load_config(_write(tmp_path, _generation_raw(target), name="e_generation"))


def test_generation_rejects_a_broken_retrieval_config(tmp_path, monkeypatch, raw):
    del raw["embedder"]["dimension"]
    _write(tmp_path, raw)
    monkeypatch.setattr(config_module, "CONFIGS_DIR", tmp_path)
    with pytest.raises(ConfigError, match=r"retrieval: a_baseline\.yaml\.embedder: missing"):
        load_config(_write(tmp_path, _generation_raw("a_baseline"), name="e_generation"))


def test_every_model_has_a_price_entry():
    prices = load_prices()["models"]
    for path in EXPERIMENTS:
        config = load_config(path)
        if isinstance(config, RetrievalConfig):
            names = [config.embedder.model] + ([config.reranker.model] if config.reranker else [])
        else:
            names = [g.model for g in config.generators]
        assert set(names) <= prices.keys(), path.name


def _write(tmp_path: Path, raw: dict, name: str = "a_baseline") -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.fixture
def raw():
    return yaml.safe_load((CONFIGS_DIR / "c_voyage_rerank.yaml").read_text()) | {"name": "a_baseline"}


def test_unknown_key_rejected(tmp_path, raw):
    raw["search"]["treshold"] = 0.5
    with pytest.raises(ConfigError, match="unknown"):
        load_config(_write(tmp_path, raw))


def test_missing_key_rejected(tmp_path, raw):
    del raw["embedder"]["dimension"]
    with pytest.raises(ConfigError, match="missing"):
        load_config(_write(tmp_path, raw))


def test_name_must_match_file(tmp_path, raw):
    with pytest.raises(ConfigError, match="file name"):
        load_config(_write(tmp_path, raw, name="something_else"))


def test_unknown_provider_rejected(tmp_path, raw):
    raw["reranker"]["provider"] = "openai"
    with pytest.raises(ConfigError, match="provider"):
        load_config(_write(tmp_path, raw))


def test_candidates_must_cover_top_k(tmp_path, raw):
    raw["reranker"]["candidates"] = 3
    with pytest.raises(ConfigError, match="candidates"):
        load_config(_write(tmp_path, raw))


def test_missing_dataset_file_rejected(tmp_path, raw):
    raw["dataset"]["cases"] = "data/nope.jsonl"
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(_write(tmp_path, raw))
