"""The gate between a model's tool call and the agent: unknown tools and invalid inputs are
rejected with the exact error text the engine sends back to the model.

Ported from parseToolCall in the engine's src/lib/tools.ts, validateRecommendation in
src/lib/recommendation-response.ts and serializePromptData in src/lib/prompt.ts (v1.0). The
engine validates with Zod; the few rules it uses are written out here. test_agent_tools.py
checks them against outputs recorded from the engine's own code."""

import json
from collections.abc import Callable
from typing import Any

# (path, message) for each problem found, in the order Zod reports them.
Issues = list[tuple[str, str]]
_MISSING = object()


class ToolCallError(ValueError):
    pass


class InvalidRecommendation(ValueError):
    pass


def _type_name(value: Any) -> str:
    """The JSON type name, as JavaScript's typeof gives it."""
    if value is None:
        return "null"
    for types, name in ((bool, "boolean"), ((int, float), "number"), (str, "string"), (list, "array")):
        if isinstance(value, types):
            return name
    return "object"


def _wrong_type(value: Any, expected: str) -> str:
    return "Required" if value is _MISSING else f"Expected {expected}, received {_type_name(value)}"


def _js_length(text: str) -> int:
    """JavaScript counts UTF-16 units, so an emoji is 2 characters."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _string(value: Any, path: str, issues: Issues, low: int = 1, high: int | None = None, ends: str = "",
            trim: bool = True) -> Any:
    if not isinstance(value, str):
        issues.append((path, _wrong_type(value, "string")))
        return None
    text = value.strip() if trim else value
    if _js_length(text) < low:
        issues.append((path, f"String must contain at least {low} character(s)"))
    if high is not None and _js_length(text) > high:
        issues.append((path, f"String must contain at most {high} character(s)"))
    if not text.endswith(ends):
        issues.append((path, f'Invalid input: must end with "{ends}"'))
    return text


def _array(value: Any, path: str, issues: Issues, item: Callable[[Any, str, Issues], Any], low: int,
           high: int | None = None) -> Any:
    if not isinstance(value, list):
        issues.append((path, _wrong_type(value, "array")))
        return None
    if high is not None and len(value) > high:  # Zod does not look at the items of an oversized array
        issues.append((path, f"Array must contain at most {high} element(s)"))
        return None
    items = [item(v, f"{path}.{i}", issues) for i, v in enumerate(value)]
    if len(value) < low:
        issues.append((path, f"Array must contain at least {low} element(s)"))
    return items


def _search_tools(raw: dict, issues: Issues) -> dict:
    return {"query": _string(raw.get("query", _MISSING), "query", issues, low=3, high=300)}


def _ask_clarifying_question(raw: dict, issues: Issues) -> dict:
    parsed = {"question": _string(raw.get("question", _MISSING), "question", issues, high=200, ends="?")}
    if "choices" in raw:
        parsed["choices"] = _array(raw["choices"], "choices", issues,
                                   lambda v, path, found: _string(v, path, found, high=60), low=2, high=5)
    return parsed


def _product(value: Any, path: str, issues: Issues) -> Any:
    if not isinstance(value, dict):
        issues.append((path, _wrong_type(value, "object")))
        return None
    # IDs and names are compared with the search results exactly, so they are not trimmed.
    return {field: _string(value.get(field, _MISSING), f"{path}.{field}", issues, trim=field == "why")
            for field in ("id", "name", "why")}


def _submit_recommendation(raw: dict, issues: Issues) -> dict:
    return {
        "tools": _array(raw.get("tools", _MISSING), "tools", issues, _product, low=1),
        "explanation": _string(raw.get("explanation", _MISSING), "explanation", issues),
    }


_PARSERS = {
    "search_tools": _search_tools,
    "ask_clarifying_question": _ask_clarifying_question,
    "submit_recommendation": _submit_recommendation,
}


def parse_tool_call(name: str, raw: Any) -> dict:
    """The validated input: strings trimmed, unknown fields dropped."""
    if name not in _PARSERS:
        raise ToolCallError(f"Unknown tool: {name}. Available tools: {', '.join(_PARSERS)}.")
    issues: Issues = []
    parsed: dict = {}
    if isinstance(raw, dict):
        parsed = _PARSERS[name](raw, issues)
    else:
        issues.append(("input", _wrong_type(raw, "object")))
    if issues:
        raise ToolCallError(f"Invalid input for {name}: " + "; ".join(f"{path}: {text}" for path, text in issues))
    return parsed


def validate_recommendation(recommendation: dict, candidates: dict[str, dict]) -> None:
    """Rejects products outside the search results, renamed products, duplicates, and products
    unavailable in Canada when any search returned one that is available."""
    ids = [tool["id"] for tool in recommendation["tools"]]
    if any(tool["id"] not in candidates or candidates[tool["id"]]["name"] != tool["name"]
           for tool in recommendation["tools"]):
        raise InvalidRecommendation("The model returned a product outside the candidate list")
    if len(set(ids)) != len(ids):
        raise InvalidRecommendation("The model returned the same product more than once")
    if any(c["canadian_available"] for c in candidates.values()) and not all(
        candidates[i]["canadian_available"] for i in ids
    ):
        raise InvalidRecommendation(
            "The model returned a product unavailable in Canada when the search results include Canadian products"
        )


def serialize_prompt_data(value: Any) -> str:
    text = json.dumps(value, indent=2, ensure_ascii=False)
    for char in "&<>\u2028\u2029":
        text = text.replace(char, f"\\u{ord(char):04x}")
    return text
