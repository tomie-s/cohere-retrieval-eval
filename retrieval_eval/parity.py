"""Is the Python agent loop close to the engine? Compares one run with the engine's saved Haiku
runs, using the engine's own regression rule and tolerance.

Ported from e2e_regressions in the engine's evals/harness/regression.py (v1.0). The reference runs
and the tolerance come from data/engine_v1.0/regression.json. The references are re-scored here, so
both sides are judged by the same code."""

import json
from pathlib import Path

from retrieval_eval.config import REPO_ROOT
from retrieval_eval.generation_scores import HARD_CHECKS, SOFT_CHECKS, case_checks, category_precision, score

ENGINE_DATA = REPO_ROOT / "data" / "engine_v1.0"


def engine_rule() -> tuple[list[str], dict]:
    """The names of the engine's reference runs, and its tolerance."""
    rule = json.loads((ENGINE_DATA / "regression.json").read_text())
    return [Path(p).stem for p in rule["reference_runs"]], rule["tolerance"]


def load_engine_run(name: str) -> dict[str, dict]:
    """A saved engine run's end-to-end results by case id, each with its status, response and usage."""
    return json.loads((ENGINE_DATA / f"{name}.json").read_text())["cases"]["e2e"]


def rescore(saved: dict[str, dict], cases: dict[str, dict], catalogue: dict[str, dict]) -> dict[str, dict]:
    return {cid: score(cases[cid], r["status"], r["response"], catalogue) for cid, r in saved.items()}


def differences(
    current: dict[str, dict], references: list[dict[str, dict]], cases: dict[str, dict], tolerance: dict
) -> list[str]:
    """Where the run falls outside the engine's tolerance. Empty means it is close."""
    lines = []
    if missing := sorted(cases.keys() - current.keys()):
        lines.append(f"{len(missing)} cases did not run: {', '.join(missing)}")
    checks = case_checks(current, cases)
    reference_checks = [case_checks(r, cases) for r in references]

    for name in HARD_CHECKS:
        if failing := sorted(cid for cid, ok in checks[name].items() if not ok):
            lines.append(f"{name}: failed for {', '.join(failing)} (every case must pass)")

    allowed = tolerance["cases_below_worst_reference"]
    for name in SOFT_CHECKS:
        worst = min(sum(r[name].values()) for r in reference_checks)
        passed = sum(checks[name].values())
        if passed < worst - allowed:
            failing = sorted(cid for cid, ok in checks[name].items() if not ok)
            lines.append(f"{name}: {passed} of {len(checks[name])} passed, the limit is {worst - allowed} "
                         f"(worst reference {worst}, minus {allowed}); failing: {', '.join(failing)}")

    precision = category_precision(current, cases)
    worst_precision = min(category_precision(r, cases) or 0 for r in references)
    limit = round(worst_precision - tolerance["category_precision_below_worst_reference"], 3)
    if precision is not None and precision < limit:
        lines.append(f"category precision: {precision}, the limit is {limit}")
    return lines
