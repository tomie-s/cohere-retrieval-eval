import pytest

from scripts.review_sheet import CRITERIA, check_same_answers, draw, reveal, sheet

MODELS = ("claude", "command")
CASES = {f"c{i}": {"id": f"c{i}", "scored": True, "expect": ["recommendation"], "ideal": [{"id": "p"}],
                   "turns": [{"role": "user", "content": f"request {i}"}]} for i in range(9)}
CATALOGUE = {"p": {"tagline": "T.", "description": "D."}}


def answers() -> dict:
    rows: dict = {m: {cid: {"response": {"type": "recommendation", "explanation": f"text {i}",
                                   "tools": [{"id": "p", "name": "P", "why": "w"}]}} for i, cid in enumerate(CASES)}
            for m in MODELS}
    rows["command"]["c0"]["response"] = None  # no answer, so it cannot be compared
    return rows


def test_the_sheet_is_blind_and_repeatable():
    order = draw(CASES, answers())
    assert order == draw(CASES, answers())
    assert len({cid for cid, _ in order}) == 5 and "c0" not in dict(order)
    text = sheet(CASES, CATALOGUE, answers())
    assert not any(model in text for model in MODELS)


def test_scores_go_back_to_the_right_model():
    order = draw(CASES, answers())
    text = sheet(CASES, CATALOGUE, answers())
    with pytest.raises(SystemExit, match="1A products is not scored"):
        reveal(text, order)
    for n, (_, models) in enumerate(order, 1):
        for letter, model in zip("AB", models, strict=True):
            for criterion in CRITERIA:
                text = text.replace(f"{n}{letter} {criterion}: _", f"{n}{letter} {criterion}: {2 if model == 'claude' else 0}")
    assert reveal(text, order) == {"claude": {c: [2] * 5 for c in CRITERIA}, "command": {c: [0] * 5 for c in CRITERIA}}


def test_scores_are_not_matched_to_other_answers():
    scored = sheet(CASES, CATALOGUE, answers()).replace("1A products: _", "1A products: 2")
    check_same_answers(scored, sheet(CASES, CATALOGUE, answers()))
    rerun = answers()
    shown = draw(CASES, rerun)[0][0]
    rerun["command"][shown]["response"] = None  # a later run where this case failed
    with pytest.raises(SystemExit, match="no longer give this sheet"):
        check_same_answers(scored, sheet(CASES, CATALOGUE, rerun))
