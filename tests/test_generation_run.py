"""A generation config through the runner, offline: the engine's pinned vectors answer the search,
and a scripted model asks for the user's own words."""

import json
import sys
from dataclasses import replace

import pytest

from retrieval_eval.config import CONFIGS_DIR, GenerationConfig, GeneratorConfig, load_config
from retrieval_eval.embedding_cache import CachedEmbedder, EmbeddingCache
from retrieval_eval.generation_runner import PROMPT_FIELDS, make_search_tools, run
from retrieval_eval.http import ProviderError
from retrieval_eval.interfaces import Embeddings
from retrieval_eval.parity import ENGINE_DATA
from retrieval_eval.voyage import engine_query_seed
from scripts import run_generation
from tests.test_agent import NO_TOOL, Scripted, ask, search

PATH = CONFIGS_DIR / "e_engine_parity.yaml"
HAIKU = GeneratorConfig("anthropic", "claude-haiku-5-5")
QUERY = "I'm 25 and want to start investing, but I don't want to pick stocks myself."


class NoVoyage:
    provider, model, dimension = "voyage", "voyage-3-lite", 512

    def embed(self, texts, input_type) -> Embeddings:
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
    with pytest.raises(ProviderError):
        _run(config, tmp_path, embedder, Stopping(ask("What goal?")), {"inv-01", "inv-02"})
    [run_dir] = (tmp_path / "runs").iterdir()
    assert [r["id"] for r in _results(run_dir)] == ["inv-01"]
    assert not (run_dir / "summary.json").exists()


@pytest.fixture
def two_cases(config, tmp_path) -> GenerationConfig:
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(config.dataset.cases.read_text().splitlines(keepends=True)[:2]))
    return replace(config, dataset=replace(config.dataset, cases=path))


class Stopping(Scripted):
    def send(self):
        if not self.replies:
            raise ProviderError("down")
        return super().send()


@pytest.fixture(autouse=True)
def git(monkeypatch) -> dict:
    """A clean tree, whatever state the real one is in while the tests run."""
    state = {"sha": "abc", "dirty": False}
    monkeypatch.setattr("retrieval_eval.manifest.git_state", lambda: dict(state))
    return state


def _stopped(config, tmp_path, embedder):
    with pytest.raises(ProviderError):
        _run(config, tmp_path, embedder, Stopping(ask("What goal?")), None)
    [run_dir] = (tmp_path / "runs").iterdir()
    return run_dir


def _resume(config, run_dir, model, embedder, repeat=1):
    return run(config, PATH, HAIKU, repeat, resume=run_dir, chat_model=model, embedder=embedder)


def test_a_stopped_run_resumes_without_repeating_finished_cases(two_cases, tmp_path, embedder):
    run_dir = _stopped(two_cases, tmp_path, embedder)
    model = Scripted(ask("What next?"))
    resumed_dir, summary = _resume(two_cases, run_dir, model, embedder)
    assert resumed_dir == run_dir and model.sends == 1
    assert [r["id"] for r in _results(run_dir)] == ["inv-01", "inv-02"]
    assert summary["cases"] == 2 and summary["usage"]["model_calls"] == 2  # both sittings are counted
    assert len(json.loads((run_dir / "manifest.json").read_text())["resumed"]) == 1
    with pytest.raises(ValueError, match="already finished"):
        _resume(two_cases, run_dir, model, embedder)


class PaidVoyage(NoVoyage):
    def embed(self, texts, input_type):
        return Embeddings([[1.0] + [0.0] * 511 for _ in texts], {"input_tokens": 7}, requests=1)


def test_embedding_usage_before_the_stop_is_kept(two_cases, tmp_path):
    def new_embedder() -> CachedEmbedder:  # each sitting is a new process, counting from zero
        cache = EmbeddingCache("voyage", "voyage-3-lite", 512, tmp_path / "cache")
        return CachedEmbedder(PaidVoyage(), cache, (engine_query_seed,), allow_paid=True)

    # Stops inside the second case, after its search was embedded: that call was paid for too.
    model = Stopping(search("first new query"), ask("What goal?"), search("second new query"))
    with pytest.raises(ProviderError):
        _run(two_cases, tmp_path, new_embedder(), model, None)
    [run_dir] = (tmp_path / "runs").iterdir()
    saved = json.loads((run_dir / "embed_usage.json").read_text())
    assert saved["embed_http_requests"] > 0

    _, summary = _resume(two_cases, run_dir, Scripted(search("third new query"), ask("What next?")), new_embedder())
    assert summary["usage"]["embed_http_requests"] == saved["embed_http_requests"] + 1
    assert summary["usage"]["embed_billed_units"] == {
        "input_tokens": saved["embed_billed_units"]["input_tokens"] + 7}


def test_a_run_without_saved_embedding_usage_is_not_resumed(two_cases, tmp_path, embedder):
    run_dir = _stopped(two_cases, tmp_path, embedder)
    (run_dir / "embed_usage.json").unlink()
    with pytest.raises(ValueError, match="embed_usage.json is missing"):
        _resume(two_cases, run_dir, Scripted(), embedder)


def test_a_run_from_uncommitted_code_is_not_resumed(two_cases, tmp_path, embedder, git):
    git["dirty"] = True  # still dirty at the same commit on resume, but perhaps with other changes
    run_dir = _stopped(two_cases, tmp_path, embedder)
    with pytest.raises(ValueError, match="uncommitted code"):
        _resume(two_cases, run_dir, Scripted(), embedder)


@pytest.mark.parametrize("fragment", [
    b'{"id": "inv-02", "sta',
    '{"id": "inv-02", "response": "épargne'.encode()[:-7],  # ends halfway through the é
])
def test_a_half_written_case_is_run_again(two_cases, tmp_path, embedder, fragment):
    run_dir = _stopped(two_cases, tmp_path, embedder)
    log = run_dir / "results.jsonl"
    before = log.read_bytes()
    log.write_bytes(before + fragment)
    _, summary = _resume(two_cases, run_dir, Scripted(ask("What next?")), embedder)
    assert log.read_bytes().startswith(before)
    assert [r["id"] for r in _results(run_dir)] == ["inv-01", "inv-02"] and summary["cases"] == 2


def test_resuming_never_rewrites_finished_cases_or_empties_a_file(two_cases, tmp_path, embedder, monkeypatch):
    run_dir = _stopped(two_cases, tmp_path, embedder)
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}

    def interrupted(path, text, *args, **kwargs):
        path.open("w").close()  # what write_text does first
        raise KeyboardInterrupt

    monkeypatch.setattr("pathlib.Path.write_text", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _resume(two_cases, run_dir, Scripted(), embedder)
    assert {name: (run_dir / name).read_bytes() for name in before} == before


def test_a_smoke_test_cannot_be_resumed(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_generation.py", str(PATH), "--allow-paid", "--resume", "x_run1_partial"])
    assert run_generation.main() == 1
    assert "Only full runs can be resumed" in capsys.readouterr().out


def test_a_run_is_not_resumed_with_another_setup(two_cases, tmp_path, embedder):
    run_dir = _stopped(two_cases, tmp_path, embedder)
    prompt = tmp_path / "other.txt"
    prompt.write_text("Something else")
    with pytest.raises(ValueError, match="prompt changed"):
        _resume(replace(two_cases, system_prompt=prompt), run_dir, Scripted(), embedder)
    with pytest.raises(ValueError, match="is not run 2"):
        _resume(two_cases, run_dir, Scripted(), embedder, repeat=2)
    assert len(_results(run_dir)) == 1


def test_unknown_cases_and_providers_leave_no_run_folder(config, tmp_path, embedder):
    with pytest.raises(ValueError, match="no such cases"):
        _run(config, tmp_path, embedder, Scripted(), {"nope"})
    with pytest.raises(NotImplementedError, match="voyage"):
        run(config, PATH, GeneratorConfig("voyage", "voyage-3-lite"), 1, runs_dir=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()
