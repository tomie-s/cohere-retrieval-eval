import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from retrieval_eval.config import CONFIGS_DIR, load_config
from retrieval_eval.interfaces import Embedder, Embeddings, Generator, Reranker
from retrieval_eval.manifest import prompt_hash, start_run

NOW = datetime(2026, 12, 20, 15, 30, tzinfo=UTC)
REQUIRED = {"models", "prompt", "dataset", "git", "date", "prices"}


def _run(tmp_path, name):
    path = CONFIGS_DIR / f"{name}.yaml"
    run_dir = start_run(load_config(path), path, runs_dir=tmp_path, now=NOW)
    return run_dir, json.loads((run_dir / "manifest.json").read_text())


def test_manifest_has_every_required_field(tmp_path):
    run_dir, manifest = _run(tmp_path, "d_cohere_stack")
    assert run_dir.name == "20261220T153000Z_d_cohere_stack"
    assert REQUIRED <= manifest.keys()
    assert [(m["role"], m["model"]) for m in manifest["models"]] == [
        ("embedder", "embed-v4.0"), ("reranker", "rerank-v3.5")]
    assert manifest["dataset"]["version"] == "engine-v1.0"
    assert manifest["dataset"]["cases"]["rows"] == 43
    assert len(manifest["git"]["sha"]) == 40
    assert manifest["date"] == "2026-12-20T15:30:00+00:00"
    assert "rerank-v3.5" in manifest["prices"]["models"]


def test_a_run_is_never_overwritten(tmp_path):
    _run(tmp_path, "a_baseline")
    with pytest.raises(FileExistsError):
        _run(tmp_path, "a_baseline")


def test_prompt_hash_tracks_the_query_prefix():
    config = load_config(CONFIGS_DIR / "a_baseline.yaml")
    same = prompt_hash(config)["sha256"]
    assert prompt_hash(config)["sha256"] == same
    assert prompt_hash(replace(config, query_prefix="Something else: "))["sha256"] != same


def test_prompt_hash_tracks_prompt_file_contents(tmp_path):
    config = load_config(CONFIGS_DIR / "e_generation.yaml")
    prompt = tmp_path / "system.txt"
    prompt.write_text("v1")
    before = prompt_hash(replace(config, prompt_files=(prompt,)))
    prompt.write_text("v2")
    assert prompt_hash(replace(config, prompt_files=(prompt,)))["sha256"] != before["sha256"]


def test_interfaces_accept_a_minimal_provider():
    class FakeEmbedder:
        provider, model, dimension = "fake", "fake-1", 2

        def embed(self, texts, input_type):
            return Embeddings(vectors=[[1.0, 0.0] for _ in texts], billed_units={"input_tokens": 1})

    assert isinstance(FakeEmbedder(), Embedder)
    assert not isinstance(FakeEmbedder(), Reranker)
    assert not isinstance(FakeEmbedder(), Generator)
