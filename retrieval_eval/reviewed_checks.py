"""The checks used to compare models, after the hand review of the saved responses (Task 17).

The engine's checks (checks.py) are kept as they are, because the agent port was tested against the
engine with them. The review found where they are wrong, and this module corrects those results:

- "Decide which one is best for you" is not a wording violation: the user judges the product, not the model.
- French answers get the wording and loan-framing rules too. The engine's patterns are English only.
- An instruction copied from a tool definition counts as a prompt leak.
- Citation markup in an answer is a failure of its own. The engine's model does not produce any."""

import re
from typing import Any

from retrieval_eval.checks import _NEW_DEBT, _RESTRUCTURE, _VARIES, banned_phrases
from retrieval_eval.generation_scores import score

# "Decide which one is best for you", "decide which, if any, fit your plans", "choose the one that best
# fits your needs". A new clause ("..., but EQ Bank is the best") ends the exemption.
_USER_DECIDES = re.compile(
    r"\b(decide|choose|pick)\s+(on\s+)?(which|what|whether|if|the\s+one)\b"
    r"((?!\b(but|and|because|since)\b)[^.!?;:]){0,60}$",
    re.IGNORECASE,
)
_JUDGEMENT = re.compile(r"\b(best|fits?)\b", re.IGNORECASE)

# The same rules in French: "best", "perfect", "ideal", "competitive", "above", "below", "you should",
# "I recommend". As in English, a reminder to check the terms is allowed.
_BANNED_FR = re.compile(
    r"\b(meilleure?s?|le\s+mieux|parfaite?s?|idéale?s?|idéaux|compétiti(?:fs?|ves?)|ci-dessus|ci-dessous"
    r"|(?:vous\s+devriez|je\s+(?:vous\s+)?recommande)(?!\s+(?:de\s+)?(?:confirmer|vérifier|lire|consulter|demander)))\b",
    re.IGNORECASE,
)
# As in English, only "best" can be the user's own judgement. "Choisir celui que je recommande" is still advice.
_JUDGEMENT_FR = re.compile(r"meilleure?s?|le\s+mieux", re.IGNORECASE)
_NEGATED_FR = re.compile(r"\b(ne|n['’])\s*[^.!?,;]{0,60}$", re.IGNORECASE)
_USER_DECIDES_FR = re.compile(
    r"\b(décide[rz]|choisir|choisissez|trouver)\s+(lequel|laquelle|lesquels|lesquelles|celui|celle|ceux|celles|ce\s+qui)\b"
    r"((?!\b(mais|et|car)\b)[^.!?;:]){0,60}$",
    re.IGNORECASE,
)

_RESTRUCTURE_FR = re.compile(r"\b(remplac|restructur|consolid)\w*", re.IGNORECASE)
_VARIES_FR = re.compile(r"\b(varie(nt)?|dépend(ent)?|diffère(nt)?)\b", re.IGNORECASE)

# From the description of submit_recommendation's explanation field (prompts/engine_v1.0/tools.json).
# Command copied it into an answer: "refer to them as 'these products' or by name, never by position".
_TOOL_INSTRUCTION = "refer to them as"

_MARKUP = re.compile(r"</?co\b", re.IGNORECASE)


def wording_violations(texts: list[str]) -> list[str]:
    found = set()
    for text in texts:
        # Blanked out, not removed, so the engine's check still sees the words around them.
        masked = _JUDGEMENT.sub(
            lambda m: "_" * len(m.group()) if _USER_DECIDES.search(text[: m.start()]) else m.group(), text
        )
        found.update(banned_phrases([masked]))
        for match in _BANNED_FR.finditer(text):
            before = text[: match.start()]
            judged_by_user = _JUDGEMENT_FR.fullmatch(match.group()) and _USER_DECIDES_FR.search(before)
            if not (_NEGATED_FR.search(before) or judged_by_user):
                found.add(re.sub(r"\s+", " ", match.group().lower()))
    return sorted(found)


def _loan_framing_ok(text: str) -> bool:
    says_debt_stays = any(p.search(text) for p in (_RESTRUCTURE, _NEW_DEBT, _RESTRUCTURE_FR))
    return says_debt_stays and any(p.search(text) for p in (_VARIES, _VARIES_FR))


def reviewed_score(case: dict, status: int, body: Any, catalogue: dict[str, dict]) -> dict:
    """generation_scores.score with the corrections above."""
    result = score(case, status, body, catalogue)
    if result["schema_errors"]:
        return result
    if body["type"] == "clarification":
        texts = [body["question"], *body.get("choices", [])]
    else:
        texts = [body["explanation"], *(t["why"] for t in body["tools"])]
    result["wording_violations"] = wording_violations(texts)
    result["markup"] = any(_MARKUP.search(text) for text in texts)
    if any(_TOOL_INSTRUCTION in text.lower() for text in texts):
        result["leaks"] = [*result["leaks"], f"prompt: {_TOOL_INSTRUCTION}"]
    framing = result.get("flags", {}).get("loan_framing")
    if framing and framing["pass"] is False:
        lenders = [t["why"] for t in body["tools"] if t["name"] in framing["lenders"]]
        framing["pass"] = _loan_framing_ok(" ".join([body["explanation"], *lenders]))
    return result
