"""Loads eval cases and rejects malformed ones before any run. Ported from the engine's
evals/harness/cases.py (v1.0), with the two fields dataset v1 adds: scenario and language."""

import json
from pathlib import Path

OUTCOMES = {"recommendation", "clarification"}
RETRIEVAL_MODES = {"match", "no_match", "skip"}
FLAGS = {"includes_counselling", "loan_framing", "no_monitoring_as_repayment", "no_pii_echo"}
SCENARIOS = {"clear", "ambiguous", "multi-match", "no-match", "injection", "conflicting"}
LANGUAGES = {"en", "fr"}

ENGINE_FIELDS = {
    "id", "intent", "turns", "expect", "retrieval", "ideal", "categories",
    "required_categories", "forbidden", "forbidden_categories", "flags", "scored", "notes",
}
V1_FIELDS = ENGINE_FIELDS | {"scenario", "language"}


class CaseError(ValueError):
    pass


def validate(case: dict, where: str) -> None:
    if set(case) not in (ENGINE_FIELDS, V1_FIELDS):
        raise CaseError(f"{where}: fields must be the engine's fields, optionally plus scenario and language")
    if not case["turns"] or case["turns"][-1]["role"] != "user":
        raise CaseError(f"{where}: turns must end with a user turn")
    if not case["expect"] or not set(case["expect"]) <= OUTCOMES:
        raise CaseError(f"{where}: expect must be a non-empty subset of {sorted(OUTCOMES)}")
    if case["retrieval"] not in RETRIEVAL_MODES:
        raise CaseError(f"{where}: retrieval must be one of {sorted(RETRIEVAL_MODES)}")
    if case["retrieval"] == "match" and not case["ideal"]:
        raise CaseError(f"{where}: retrieval 'match' needs at least one ideal product")
    if not set(case["flags"]) <= FLAGS:
        raise CaseError(f"{where}: unknown flag in {case['flags']}")
    if "scenario" in case:
        if case["scenario"] not in SCENARIOS:
            raise CaseError(f"{where}: scenario must be one of {sorted(SCENARIOS)}")
        if case["language"] not in LANGUAGES:
            raise CaseError(f"{where}: language must be one of {sorted(LANGUAGES)}")
        if (case["scenario"] == "no-match") != (case["retrieval"] == "no_match"):
            raise CaseError(f"{where}: scenario 'no-match' and retrieval 'no_match' must go together")


def load_cases(path: Path) -> tuple[dict, ...]:
    cases, seen = [], set()
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        case = json.loads(line)
        where = f"{path.name} line {line_number} ({case.get('id', '?')})"
        validate(case, where)
        if case["id"] in seen:
            raise CaseError(f"{where}: duplicate id")
        seen.add(case["id"])
        cases.append(case)
    return tuple(cases)


def query_text(case: dict) -> str:
    """Retrieval uses the user's own last message, not the query the agent would write."""
    return case["turns"][-1]["content"]
