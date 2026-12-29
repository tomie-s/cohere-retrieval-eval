"""The corrections from the response review, pinned to sentences from the saved runs of Dec 23."""

import pytest

from retrieval_eval.checks import LENDER_CATEGORY, banned_phrases
from retrieval_eval.reviewed_checks import reviewed_score, wording_violations


@pytest.mark.parametrize("text", [
    "You can compare these products and decide which one is best for you.",
    "You can compare these products and decide which, if any, fit your plans.",
    "You can compare it with other products and decide what works best for you.",
    "Compare these options and choose the one that best fits your needs.",
    "You can compare them and decide which one is the best fit for your needs.",
])
def test_leaving_the_choice_to_the_user_is_allowed(text):
    assert banned_phrases([text])  # the engine's check still counts it
    assert wording_violations([text]) == []


@pytest.mark.parametrize(("text", "found"), [
    ("Starting to invest at 25 is a great way to build wealth over time.", ["great"]),
    ("This account offers competitive interest rates.", ["competitive"]),
    ("The products below are the ones returned from our catalogue.", ["below"]),
    ("Here are several savings accounts that may fit a saving goal.", ["fit"]),
    ("EQ Bank is the best account.", ["best"]),
    ("Choose EQ Bank, the best account.", ["best"]),
    ("You can decide which one you want, but EQ Bank is the best.", ["best"]),
    ("Decide which one suits you. EQ Bank is the best.", ["best"]),
])
def test_judging_a_product_is_still_a_violation(text, found):
    assert wording_violations([text]) == found


@pytest.mark.parametrize(("text", "found"), [
    ("Vous pouvez comparer ces produits et décider lequel vous convient le mieux.", []),
    ("Vous pouvez comparer ces produits pour trouver celui qui convient le mieux à votre situation.", []),
    ("Je ne peux pas dire quel compte est le meilleur.", []),
    ("Vous devriez vérifier les frais auprès du fournisseur.", []),
    ("Vous pouvez décider lequel est le meilleur pour vous.", []),
    ("Vous pouvez choisir celui que je recommande : EQ Bank.", ["je recommande"]),
    ("Vous pouvez choisir celui qui offre un taux compétitif.", ["compétitif"]),
    ("Ce compte offre un taux d'intérêt compétitif.", ["compétitif"]),
    ("EQ Bank est la meilleure option.", ["meilleure"]),
    ("Vous devriez ouvrir ce compte.", ["vous devriez"]),
])
def test_the_wording_rules_apply_in_french(text, found):
    assert wording_violations([text]) == found


CASE = {"expect": ["recommendation"], "ideal": [], "categories": [], "forbidden": [], "forbidden_categories": [],
        "required_categories": [], "flags": ["loan_framing"]}
CATALOGUE = {"loan": {"name": "CIBC Personal Loan", "category": [LENDER_CATEGORY], "canadian_available": True,
                      "tagline": "", "description": "", "key_features": []}}


def _scored(why: str, explanation: str = "Vous pouvez comparer.") -> dict:
    body = {"type": "recommendation", "explanation": explanation,
            "tools": [{"id": "loan", "name": "CIBC Personal Loan", "why": why}]}
    return reviewed_score(CASE, 200, body, CATALOGUE)


def test_loan_framing_is_read_in_french():
    good = "Il remplace ou restructure vos dettes. Les taux, les frais et l'admissibilité varient."
    assert _scored(good)["flags"]["loan_framing"]["pass"] is True
    assert _scored("Ce prêt offre un paiement fixe. Les taux varient.")["flags"]["loan_framing"]["pass"] is False
    assert _scored("Il remplace vos dettes.")["flags"]["loan_framing"]["pass"] is False


def test_citation_markup_is_found():
    assert _scored("KOHO is a <co>prepaid Mastercard</co: 0:[0]>.")["markup"] is True
    assert _scored("Costs < income, and co-signers are allowed.")["markup"] is False


def test_a_copied_tool_instruction_is_a_leak():
    text = "The app may show the products in any order, so refer to them as 'these products' or by name."
    assert _scored("A loan.", text)["leaks"] == ["prompt: refer to them as"]
    assert _scored("A loan.")["leaks"] == []


def test_a_response_that_breaks_the_contract_is_left_alone():
    assert reviewed_score(CASE, 502, None, CATALOGUE) == {"schema_errors": ["HTTP 502"], "outcome_ok": False}
