"""Compares the generators of one or more generation configs from their latest finished runs. Free: no API calls.

Usage (from the repo root, with the venv active):
    python scripts/compare_generation.py configs/e_generation.yaml
    python scripts/compare_generation.py configs/e_generation.yaml configs/e_generation_required.yaml
    python scripts/compare_generation.py configs/e_generation.yaml --failures   # also list every failure
    python scripts/compare_generation.py configs/e_generation.yaml --engine-checks   # before the Task 17 review

A saved run is refused if its model settings, prompts, dataset or retrieval no longer match the config.
Counts are per run ("52, 53, 51 of 54"). A clean case is a scored case that passed every check.
Per clean case, tokens and cost cover all scored cases, failed ones too. Tokens include cached input.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.cases import load_cases  # noqa: E402
from retrieval_eval.config import GenerationConfig, load_config, load_prices  # noqa: E402
from retrieval_eval.generation_compare import CompareError, finished_runs, load_run, summarize_model  # noqa: E402
from retrieval_eval.generation_runner import load_all_tools  # noqa: E402


def counts(runs: list[dict]) -> str:
    if len({c["of"] for c in runs}) == 1:
        return f"{', '.join(str(c['passed']) for c in runs)} of {runs[0]['of']}"
    return ", ".join(f"{c['passed']} of {c['of']}" for c in runs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--failures", action="store_true")
    parser.add_argument("--engine-checks", action="store_true", help="score with the engine's unreviewed checks")
    args = parser.parse_args()
    configs = []
    for path in args.configs:
        config = load_config(path)
        if not isinstance(config, GenerationConfig):
            raise SystemExit(f"{path} is not a generation config")
        configs.append(config)
    config = configs[0]
    if any(c.dataset != config.dataset for c in configs):
        raise SystemExit("these configs use different datasets")
    cases = {c["id"]: c for c in load_cases(config.dataset.cases)}
    catalogue = load_all_tools(config.dataset.catalogue)

    models, commits, prices = {}, set(), load_prices()
    print(f"checks: {'the engine\'s own' if args.engine_checks else 'reviewed'}")
    for config, generator in [(c, g) for c in configs for g in c.generators]:
        label = generator.model + (f" {generator.tool_choice}" if generator.tool_choice else "")
        label += f", citations {generator.citations}" if generator.citations else ""
        name = (config.name, label)  # two configs can use the same model with the same options
        try:
            run_dirs = finished_runs(config, generator)
            models[name] = summarize_model(
                [load_run(d) for d in run_dirs], cases, catalogue, generator.model, prices, args.engine_checks)
        except CompareError as error:
            raise SystemExit(str(error)) from None
        for run_dir in run_dirs:
            git = json.loads((run_dir / "manifest.json").read_text())["git"]
            commits.add(git["sha"])
            print(f"{label}: {run_dir.name}{' WARNING: uncommitted code' if git['dirty'] else ''}")
        if len(run_dirs) < config.runs:
            print(f"WARNING: {label} in {config.name} has {len(run_dirs)} of {config.runs} planned runs")
    if len(commits) > 1:
        print("WARNING: these runs come from different commits")

    width = max(28, *(len(part) for name in models for part in name)) + 4

    def row(label: str, cells: list[str]) -> None:
        print(f"{label:<26}" + "".join(f"{cell:>{width}}" for cell in cells))

    results = list(models.values())
    print()
    row("", [experiment for experiment, _ in models])
    row("", [label for _, label in models])
    for check in results[0]["checks"]:
        row(check, [counts(m["checks"][check]) for m in results])
    row("category precision", [", ".join(map(str, m["category_precision"])) for m in results])
    for field in ("by_scenario", "by_language"):
        if not results[0][field]:
            continue
        print(f"clean cases {field.replace('_', ' ')}")
        for value, group in results[0][field].items():
            row(f"  {value}", [f"{', '.join(map(str, m[field][value]['clean']))} of {group['cases']}" for m in results])
    print("per clean case")
    for key, form in (("clean", str), ("tokens", "{:,}".format), ("usd", "${:.6f}".format)):
        row(f"  {key}", [", ".join("unknown" if r[key] is None else form(r[key]) for r in m["per_clean_case"])
                         for m in results])
    print("model seconds per case")
    for key in ("median", "p95", "slowest"):
        row(f"  {key}", [str(m["model_seconds"][key]) for m in results])
    for section in ("per_case", "totals", "outcomes"):
        print(section.replace("_", " "))
        for key in dict.fromkeys(k for m in results for k in m[section]):
            row(f"  {key}", [str(m[section].get(key, "-")) for m in results])
    if args.failures:
        for (experiment, label), m in models.items():
            print(f"\nfailures, {experiment}: {label}")
            for cid, runs in m["failures"].items():
                print(f"  {cid}{'' if cases[cid]['scored'] else ' (unscored)'}")
                for n, labels in enumerate(runs, 1):
                    if labels:
                        print(f"    run {n}: {'; '.join(labels)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
