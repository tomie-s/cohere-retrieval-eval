"""A generation config through the runner, offline: the engine's pinned vectors answer the search,
and a scripted model asks for the user's own words."""

import json
from dataclasses import replace

import pytest

from retrieval_eval.config import CONFIGS_DIR, GenerationConfig, Model, load_config
from retrieval_eval.embedding_cache import CachedEmbedder, EmbeddingCache
from retrieval_eval.generation_runner import PROMPT_FIELDS, make_search_tools, run
from retrieval_eval.http import ProviderError
from retrieval_eval.parity import ENGINE_DATA
from retrieval_eval.voyage import engine_query_seed
from tests.test_agent import NO_TOOL, Scripted, ask, search

PATH = CONFIGS_DIR / "e_engine_parity.yaml"
HAIKU = Model("anthropic", "claude-haiku-5-5")
QUERY = "I'm 25 and want to start investing, but I don't want to pick stocks myself."


class NoVoyage:
    provider, model, dimension = "voyage", "voyage-3-lite", 512

    def embed(self, texts, input_type):
        raise AssertionError("no paid calls in tests")


@pytest.fixture
def config() -> GenerationConfig:
    c = load_config(PATH)
    assert isinstance(c, GenerationConfig)
    return c


@pytest.fixture
def embedder(tmp_path) -> CachedEmbedder:
    return CachedEmbedder(NoVoyage(), EmbeddingCache("voyage", "voyage-3-lite", 512, tmp_path / "cache"),
                          (engine_query_seed,))


def _run(config, tmp_path, embedder, model, only):
    return run(config, PATH, HAIKU, 1, only=only, runs_dir=tmp_path / "runs", chat_model=model, embedder=embedder)


def _results(run_dir) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]


def test_search_returns_what_the_engine_returned(config, embedder):
    search_tools = make_search_tools(config.retrieval, embedder)
    recorded = json.loads((ENGINE_DATA / "completion-run1.json").read_text())["cases"]["retrieval"]
    tools = search_tools(QUERY)
    assert [t["name"] for t in tools] == [p["name"] for p in recorded["inv-01"]["returned"]]
    assert all(tuple(t) == PROMPT_FIELDS for t in tools)


def test_a_run_is_recorded(config, tmp_path, embedder):
    model = Scripted(search(QUERY), ask("What is your goal?"))
    run_dir, summary = _run(config, tmp_path, embedder, model, {"inv-01"})
    assert run_dir.name.endswith("_e_engine_parity_claude-haiku-5-5_run1_partial")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["prompt"]["inputs"].keys() == {
        "prompts/engine_v1.0/system_prompt.txt", "prompts/engine_v1.0/tools.json"}
    [row] = _results(run_dir)
    assert row["response"] == {"type": "clarification", "question": "What is your goal?"}
    assert row["scores"]["outcome_ok"] is False
    assert (row["usage"]["model_calls"], row["usage"]["searches"]) == (2, 1)
    assert len(row["steps"][0]["returned"]) == 4
    assert summary["checks"]["outcome"] == {"passed": 0, "of": 1}
    # 200 input and 40 output tokens at $0.10 and $0.50 per million.
    assert summary["usage"]["billed_units"] == {"input_tokens": 200, "output_tokens": 40}


def test_the_manifest_names_only_the_model_that_ran(tmp_path, embedder):
    path = CONFIGS_DIR / "e_generation.yaml"
    config = load_config(path)
    assert isinstance(config, GenerationConfig)
    run_dir, _ = run(config, path, HAIKU, 2, only={"inv-01"}, runs_dir=tmp_path / "runs",
                     chat_model=Scripted(ask("What goal?")), embedder=embedder)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert [m["model"] for m in manifest["models"]] == ["claude-haiku-5-5"]


def test_an_exhausted_run_is_a_failed_case_not_a_crash(config, tmp_path, embedder):
    run_dir, summary = _run(config, tmp_path, embedder, Scripted(*[NO_TOOL] * 4), {"mt-01"})
    [row] = _results(run_dir)
    assert (row["status"], row["response"], row["usage"]["outcome"]) == (502, None, "agent_exhausted")
    assert summary["usage"]["billed_units"]["input_tokens"] == 400  # still paid for
    assert summary["checks"]["schema"] == {"passed": 0, "of": 1}


def test_a_provider_failure_stops_the_run_but_keeps_finished_cases(config, tmp_path, embedder):
    class Failing(Scripted):
        def send(self):
            if not self.replies:
                raise ProviderError("down")
            return super().send()

    with pytest.raises(ProviderError):
        _run(config, tmp_path, embedder, Failing(ask("What goal?")), {"inv-01", "inv-02"})
    [run_dir] = (tmp_path / "runs").iterdir()
    assert [r["id"] for r in _results(run_dir)] == ["inv-01"]
    assert not (run_dir / "summary.json").exists()


def test_unknown_cases_and_providers_leave_no_run_folder(config, tmp_path, embedder):
    with pytest.raises(ValueError, match="no such cases"):
        _run(config, tmp_path, embedder, Scripted(), {"nope"})
    with pytest.raises(NotImplementedError, match="cohere"):
        run(replace(config), PATH, Model("cohere", "command-a-03-2025"), 1, runs_dir=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()
