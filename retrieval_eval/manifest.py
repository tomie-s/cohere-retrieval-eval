"""Every run gets its own folder under runs/ with a manifest.json written before any API call,
so even a run that crashes records exactly what it was: model IDs, prompt hash, dataset
version, git SHA, date and the price table in force."""

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import yaml

from retrieval_eval.config import CONFIGS_DIR, REPO_ROOT, ExperimentConfig, RetrievalConfig, load_prices
from retrieval_eval.tool_text import template_sha256

RUNS_DIR = REPO_ROOT / "runs"
PACKAGES = ("cohere", "httpx", "anthropic")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _relative(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def prompt_hash(config: ExperimentConfig) -> dict:
    """What the models are told. Retrieval: the query prefix, the tool-text template's name and
    a hash of its source code (so editing the template changes the hash). Generation: the
    exact bytes of the system prompt and tool definition files."""
    if isinstance(config, RetrievalConfig):
        inputs = {
            "query_prefix": config.query_prefix,
            "document_template": config.document_template,
            "document_template_sha256": template_sha256(config.document_template),
        }
    else:
        inputs = {_relative(p): sha256_file(p) for p in sorted(config.prompt_files)}
    return {"sha256": _sha256_json(inputs), "inputs": inputs}


def models(config: ExperimentConfig) -> list[dict]:
    if isinstance(config, RetrievalConfig):
        rows = [{"role": "embedder", **asdict(config.embedder)}]
        if config.reranker:
            rows.append({"role": "reranker", **asdict(config.reranker)})
        return rows
    return [{"role": "generator", **asdict(g)} for g in config.generators]


def dataset(config: ExperimentConfig) -> dict:
    def describe(path: Path) -> dict:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
        return {"path": _relative(path), "sha256": sha256_file(path), "rows": len(lines)}

    return {
        "version": config.dataset.version,
        "cases": describe(config.dataset.cases),
        "catalogue": describe(config.dataset.catalogue),
    }


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()

    # A dirty tree means the code that ran is not exactly the commit recorded here.
    return {"sha": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}


def environment() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "packages": versions}


def config_file(path: Path) -> dict:
    return {"path": _relative(path), "sha256": sha256_file(path), "contents": yaml.safe_load(path.read_text())}


def retrieval_dependency(config: RetrievalConfig) -> dict:
    """A generation run's retrieval settings, recorded in full: they decide what context the
    generators see, so a change to them has to show up in the generation manifest."""
    return {
        "experiment": config.name,
        "config": config_file(CONFIGS_DIR / f"{config.name}.yaml"),
        "models": models(config),
        "prompt": prompt_hash(config),
        "search": asdict(config.search),
    }


def build_manifest(config: ExperimentConfig, config_path: Path, run_id: str, now: datetime) -> dict:
    manifest = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "experiment": config.name,
        "kind": "retrieval" if isinstance(config, RetrievalConfig) else "generation",
        "config": config_file(config_path),
        "models": models(config),
        "prompt": prompt_hash(config),
        "dataset": dataset(config),
        "git": git_state(),
        "prices": load_prices(),
        "environment": environment(),
    }
    if not isinstance(config, RetrievalConfig):
        manifest["retrieval"] = retrieval_dependency(config.retrieval)
    return manifest


def start_run(
    config: ExperimentConfig,
    config_path: Path,
    runs_dir: Path = RUNS_DIR,
    now: datetime | None = None,
    step: str | None = None,
) -> Path:
    """Creates runs/<UTC time>_<experiment>[_<step>]/ with manifest.json and returns the folder.
    step names a run that does only part of an experiment, such as embedding the tools."""
    now = now or datetime.now(UTC)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_{config.name}" + (f"_{step}" if step else "")
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)  # fails if the folder exists, so a run is never overwritten
    manifest = build_manifest(config, Path(config_path).resolve(), run_id, now)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return run_dir
