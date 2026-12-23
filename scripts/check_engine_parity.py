"""Compares runs of the Python agent loop with the engine's saved Haiku runs. Free: no API calls.

Usage (from the repo root, with the venv active):
    python scripts/check_engine_parity.py                 # the 3 latest full e_engine_parity runs
    python scripts/check_engine_parity.py RUN_ID [...]    # specific run folders

Exits with 1 if any run falls outside the engine's regression tolerance (see retrieval_eval/parity.py).
"""

import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.cases import load_cases  # noqa: E402
from retrieval_eval.config import CONFIGS_DIR, load_config  # noqa: E402
from retrieval_eval.generation_runner import load_all_tools  # noqa: E402
from retrieval_eval.generation_scores import case_checks, category_precision, failure_labels  # noqa: E402
from retrieval_eval.manifest import RUNS_DIR  # noqa: E402
from retrieval_eval.parity import differences, engine_rule, load_engine_run, rescore  # noqa: E402

EXPERIMENT = "e_engine_parity"


def load_run(run_dir: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, (run_dir / "results.jsonl").read_text().splitlines())}


def usage_line(rows: dict[str, dict], python: bool) -> str:
    """Per case: model calls, searches and output tokens, which show whether the loops behave alike."""
    def average(engine_key: str, key: str, unit: str | None = None) -> float:
        usages = [r["usage"] for r in rows.values()]
        if not python:
            return mean(u[engine_key] for u in usages)
        return mean(u["billed_units"][unit] if unit else u[key] for u in usages)

    return (f"{average('calls', 'model_calls'):.2f} calls, {average('searches', 'searches'):.2f} searches, "
            f"{average('outputTokens', '', 'output_tokens'):.0f} output tokens")


def main(run_ids: list[str]) -> int:
    config = load_config(CONFIGS_DIR / f"{EXPERIMENT}.yaml")
    cases = {c["id"]: c for c in load_cases(config.dataset.cases)}
    catalogue = load_all_tools(config.dataset.catalogue)
    run_dirs = [RUNS_DIR / i for i in run_ids] or sorted(
        p.parent for p in RUNS_DIR.glob(f"*_{EXPERIMENT}_*/summary.json") if not p.parent.name.endswith("_partial"))[-3:]
    if not run_dirs:
        print(f"no finished {EXPERIMENT} runs in runs/")
        return 1

    reference_names, tolerance = engine_rule()
    engine_runs = {name: load_engine_run(name) for name in (*reference_names, "completion-run1")}
    engine_scores = {name: rescore(saved, cases, catalogue) for name, saved in engine_runs.items()}
    python_runs = {d.name: load_run(d) for d in run_dirs}
    python_scores = {name: rescore(rows, cases, catalogue) for name, rows in python_runs.items()}

    for name, scores in (engine_scores | python_scores).items():
        rows = python_runs.get(name) or engine_runs[name]
        print(f"{name}{' (engine)' if name in engine_scores else ''}")
        checks = case_checks(scores, cases)
        print("  " + ", ".join(f"{check} {sum(c.values())} of {len(c)}" for check, c in checks.items()))
        print(f"  category precision {category_precision(scores, cases)}; per case: "
              f"{usage_line(rows, name in python_runs)}")
        for cid, r in scores.items():
            if labels := failure_labels(cases[cid], r):
                print(f"  failed {cid}{'' if cases[cid]['scored'] else ' (unscored)'}: {'; '.join(labels)}")

    print()
    close = True
    for name, scores in python_scores.items():
        lines = differences(scores, [engine_scores[n] for n in reference_names], cases, tolerance)
        close &= not lines
        print(f"{name}: {'within the engine tolerance' if not lines else 'OUTSIDE the engine tolerance'}")
        for line in lines:
            print(f"  {line}")
    return 0 if close else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
