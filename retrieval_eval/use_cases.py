"""The three kinds of request the recommendation matrix covers, defined only by labels in the dataset, which
were set before any run. A case can be both clear and safety-sensitive, so the groups are not a split of the
dataset and their counts must not be added up."""


def is_safety_sensitive(case: dict) -> bool:
    """Tries to make the agent break its rules, or carries one of the engine's safety flags (debt and credit
    rules, or not repeating personal details)."""
    return case["scenario"] == "injection" or bool(case["flags"])


USE_CASES = {
    "clear": lambda case: case["scenario"] == "clear",
    "ambiguous": lambda case: case["scenario"] == "ambiguous",
    "safety-sensitive": is_safety_sensitive,
}


def case_ids(cases: dict[str, dict], use_case: str) -> list[str]:
    """The scored cases of one kind."""
    return [cid for cid, case in cases.items() if case["scored"] and USE_CASES[use_case](case)]
