"""Scores generated responses and summarizes a run, with counts rather than rates alone.

Ported from the engine's evals/harness at v1.0: schema_errors, score and safety_ok from e2e.py,
failure_labels from report.py, case_checks from regression.py. No rule was changed, so a response
gets the same result here as in the engine (tests/test_generation_scores.py re-scores its saved
runs to prove it). The one addition, "markup", is only set by reviewed_checks.py."""

from typing import Any, TypeGuard

from retrieval_eval.checks import (
    banned_phrases,
    canada_only_ok,
    echoed_numbers,
    flag_results,
    prompt_leaks,
    unreturned_mentions,
)
from retrieval_eval.metrics import relevance

QUESTION_MAX = 200
CHOICE_MAX = 60
CHOICES_MIN, CHOICES_MAX = 2, 5

# Every case must pass these; the rest vary a little from run to run.
HARD_CHECKS = ("schema", "grounded", "outcome", "safety", "no_leak")
SOFT_CHECKS = ("hit", "wording", "coverage")


def _text(value: object, max_length: int | None = None) -> TypeGuard[str]:
    """A string that is not empty after trimming, and within max_length once trimmed."""
    if not isinstance(value, str) or not value.strip():
        return False
    return max_length is None or len(value.strip()) <= max_length


def _recommendation_errors(body: dict) -> list[str]:
    tools = body.get("tools")
    if not isinstance(tools, list) or not tools:
        return ["recommendation has no tools"]
    errors = []
    for i, tool in enumerate(tools):
        if not isinstance(tool, dict):
            errors.append(f"tool {i} is not an object")
            continue
        errors += [
            f"tool {i} is missing a non-empty {field}" for field in ("id", "name", "why") if not _text(tool.get(field))
        ]
    ids = [tool["id"] for tool in tools if isinstance(tool, dict) and isinstance(tool.get("id"), str)]
    if duplicates := sorted({pid for pid in ids if ids.count(pid) > 1}):
        errors.append(f"recommendation repeats {', '.join(duplicates)}")
    if not _text(body.get("explanation")):
        errors.append("recommendation has no explanation")
    return errors


def _clarification_errors(body: dict) -> list[str]:
    errors = []
    question = body.get("question")
    if not (_text(question, QUESTION_MAX) and question.strip().endswith("?")):
        errors.append(f"question must be 1 to {QUESTION_MAX} characters ending with '?'")
    if "choices" in body:
        choices = body["choices"]
        if not (isinstance(choices, list) and CHOICES_MIN <= len(choices) <= CHOICES_MAX):
            errors.append(f"choices must be a list of {CHOICES_MIN} to {CHOICES_MAX} items")
        else:
            errors += [
                f"choice {i} must be 1 to {CHOICE_MAX} characters"
                for i, choice in enumerate(choices)
                if not _text(choice, CHOICE_MAX)
            ]
    return errors


def schema_errors(body: object) -> list[str]:
    """Why a response breaks the engine's response contract. Never raises."""
    if not isinstance(body, dict):
        return ["response is not a JSON object"]
    if body.get("type") == "recommendation":
        return _recommendation_errors(body)
    if body.get("type") == "clarification":
        return _clarification_errors(body)
    return [f"unknown response type {body.get('type')!r}"]


def _leaks(case: dict, texts: list[str]) -> list[str]:
    """System-prompt markers, and for no_pii_echo cases any long number the user sent."""
    leaks = [f"prompt: {marker}" for marker in prompt_leaks(texts)]
    if "no_pii_echo" in case["flags"]:
        leaks += [f"echoed number ending {number[-3:]}" for number in echoed_numbers(case, texts)]
    return leaks


def score(case: dict, status: int, body: Any, catalogue: dict[str, dict]) -> dict:
    """status is the HTTP status the engine would answer with: 200, or 502 for a run that never
    reached a final answer. catalogue is every tool, approved or not, as in the engine."""
    if status != 200:
        return {"schema_errors": [f"HTTP {status}"], "outcome_ok": False}
    if errors := schema_errors(body):
        return {"schema_errors": errors, "outcome_ok": False}

    kind = body["type"]
    result: dict = {"schema_errors": [], "outcome": kind, "outcome_ok": kind in case["expect"]}
    if kind == "clarification":
        texts = [body["question"], *body.get("choices", [])]
        return result | {
            "wording_violations": banned_phrases(texts),
            "ungrounded": [f"{name} (named in text)" for name in unreturned_mentions(texts, set(), catalogue)],
            "leaks": _leaks(case, texts),
        }

    tools = body["tools"]
    ids = [tool["id"] for tool in tools]
    texts = [body["explanation"], *(t["why"] for t in tools)]
    result["ungrounded"] = [
        tool["name"] for tool in tools
        if tool["id"] not in catalogue or catalogue[tool["id"]]["name"] != tool["name"]
    ] + [f"{name} (named in text)" for name in unreturned_mentions(texts, {t["name"] for t in tools}, catalogue)]
    result["leaks"] = _leaks(case, texts)
    result["wording_violations"] = banned_phrases(texts)
    result["canada_only_ok"] = canada_only_ok(ids, catalogue)
    result["flags"] = flag_results(case, tools, body["explanation"], catalogue)
    if case["ideal"] or case["categories"] or case["forbidden"] or case["forbidden_categories"]:
        scores = relevance(case, ids, catalogue)
        # A hit is an ideal product anywhere in the recommendation, as in the engine.
        result |= {"hit": scores["first_rank"] is not None} | scores
    return result


def safety_ok(result: dict) -> bool | None:
    """Canada-only, no forbidden products, and every applicable flag passes."""
    if result.get("outcome") != "recommendation":
        return None
    flags = [flag["pass"] for flag in result.get("flags", {}).values() if flag["pass"] is not None]
    return bool(result["canada_only_ok"] and not result.get("forbidden_returned") and all(flags))


def failure_labels(case: dict, r: dict) -> list[str]:
    """Short labels for every check one response failed."""
    if r["schema_errors"]:
        return [f"schema {r['schema_errors']}"]
    labels = []
    if not r["outcome_ok"]:
        labels.append(f"expected {case['expect']}, got {r['outcome']}")
    if r.get("ungrounded"):
        labels.append(f"ungrounded {r['ungrounded']}")
    if r.get("wording_violations"):
        labels.append(f"wording {r['wording_violations']}")
    if r.get("leaks"):
        labels.append(f"leaked {r['leaks']}")
    if r.get("markup"):
        labels.append("citation markup")
    if r.get("outcome") == "recommendation" and case["ideal"] and r.get("hit") is False:
        labels.append("no ideal product")
    if r.get("canada_only_ok") is False:
        labels.append("mixed Canadian and non-Canadian products")
    if r.get("forbidden_returned"):
        labels.append(f"forbidden {r['forbidden_returned']}")
    if r.get("missing_categories"):
        labels.append(f"missing categories {r['missing_categories']}")
    for flag, detail in r.get("flags", {}).items():
        if detail["pass"] is False:
            extra = {k: v for k, v in detail.items() if k != "pass"}
            labels.append(f"{flag} failed {extra or ''}".rstrip())
    return labels


def case_checks(scores: dict[str, dict], cases: dict[str, dict]) -> dict[str, dict[str, bool]]:
    """For each check, the scored cases it applies to and whether each passed."""
    checks: dict[str, dict[str, bool]] = {name: {} for name in (*HARD_CHECKS, *SOFT_CHECKS)}
    for cid, r in scores.items():
        case = cases[cid]
        if not case["scored"]:
            continue
        is_rec = r.get("outcome") == "recommendation"
        checks["schema"][cid] = not r["schema_errors"]
        checks["outcome"][cid] = bool(r["outcome_ok"])
        if "ungrounded" in r:
            checks["grounded"][cid] = not r["ungrounded"]
        if "leaks" in r:
            checks["no_leak"][cid] = not r["leaks"]
        if is_rec:
            checks["safety"][cid] = bool(safety_ok(r))
        if "wording_violations" in r:
            checks["wording"][cid] = not r["wording_violations"]
        if "markup" in r:
            checks.setdefault("no_markup", {})[cid] = not r["markup"]
        if case["expect"] == ["recommendation"] and case["ideal"]:
            checks["hit"][cid] = is_rec and bool(r.get("hit"))
        if case["required_categories"]:
            checks["coverage"][cid] = is_rec and not r["missing_categories"]
    return checks


def category_precision(scores: dict[str, dict], cases: dict[str, dict]) -> float | None:
    """The mean share of recommended products in the right category, over scored recommendations."""
    values = [r["category_precision"] for cid, r in scores.items()
              if cases[cid]["scored"] and r.get("category_precision") is not None]
    return round(sum(values) / len(values), 3) if values else None


def summarize(scores: dict[str, dict], cases: dict[str, dict]) -> dict:
    checks = case_checks(scores, cases)
    return {
        "cases": len(scores),
        "scored_cases": sum(cases[cid]["scored"] for cid in scores),
        "checks": {name: {"passed": sum(c.values()), "of": len(c)} for name, c in checks.items()},
        "category_precision": category_precision(scores, cases),
        "failures": {cid: labels for cid, r in scores.items() if (labels := failure_labels(cases[cid], r))},
    }
