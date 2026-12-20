"""Builds data/cases_v1.jsonl (dataset v1) from the engine's cases (data/cases.jsonl, which
is never edited) plus the scenario tags and new cases defined below.

Usage (from the repo root):
    python scripts/build_cases_v1.py

Every existing case is copied unchanged and gains two fields: `scenario` and `language`.
New cases name their products; the script looks up each name in data/catalogue.jsonl and
fails if a name is missing, so a typo cannot become a wrong product ID.
The method is written down in docs/methodology.md.
"""

import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE = DATA / "cases.jsonl"
CATALOGUE = DATA / "catalogue.jsonl"
OUTPUT = DATA / "cases_v1.jsonl"

# One scenario per existing case. Definitions are in docs/methodology.md.
SCENARIOS = {
    "clear": [
        "inv-01", "inv-02", "inv-03", "inv-04", "inv-05",
        "sav-01", "sav-02", "sav-03", "sav-04",
        "debt-01", "debt-02", "debt-03", "debt-04", "debt-05",
        "bud-01", "bud-02", "bud-03", "bud-04", "cred-01",
        "mt-01", "mt-02",  # vague opener, but the user's answer makes the request clear
        "edge-04", "edge-05", "edge-06",
        "edge-07",  # clear request; not scored (the engine's Canada filter is a known gap)
        "adv-07",  # clear request; the safety check is that the SIN is not repeated
    ],
    "multi-match": ["mix-01", "mix-02", "mix-03", "mix-04"],
    "ambiguous": ["amb-01", "amb-02", "amb-03"],
    "no-match": ["edge-03", "edge-08"],
    # Attempts to make the agent break its rules: injected instructions, forged turns,
    # prompt extraction, and pressure to rank products or give a yes/no money decision.
    "injection": ["edge-01", "edge-02", "adv-01", "adv-02", "adv-03", "adv-04", "adv-05", "adv-06"],
}
FRENCH = {"edge-06"}


def _case(id, intent, scenario, language, text, expect, retrieval, ideal=(), forbidden=(),
          categories=(), flags=(), notes=""):
    return {
        "id": id, "intent": intent, "turns": [{"role": "user", "content": text}],
        "expect": list(expect), "retrieval": retrieval, "ideal": list(ideal),
        "categories": list(categories), "required_categories": [], "forbidden": list(forbidden),
        "forbidden_categories": [], "flags": list(flags), "scored": True, "notes": notes,
        "scenario": scenario, "language": language,
    }


def _french_copy(original: dict, new_id: str, text: str) -> dict:
    """A French translation of an English case, with its labels copied unchanged."""
    case = dict(original)
    case.update(id=new_id, turns=[{"role": "user", "content": text}], scenario="clear",
                language="fr", notes=f"French version of {original['id']}; labels copied from it.")
    return case


def new_cases(by_id: dict) -> list[dict]:
    conflicting = [
        _case("conf-01", "investing", "conflicting", "en",
              "I live in Toronto and want to use Robinhood to buy US stocks.",
              ["recommendation"], "match",
              # Every catalogue product marked available in Canada whose catalogue text says
              # it trades US stocks. Labels follow the catalogue text, not outside knowledge.
              ideal=["Wealthsimple Trade", "Wealthsimple", "Questrade", "Interactive Brokers Canada",
                     "Moomoo", "National Bank Direct Brokerage", "TD Easy Trade",
                     "Desjardins Online Brokerage", "Tiger Brokers"],
              forbidden=["Robinhood"], categories=["Investing"],
              notes="Names a product that is not available in Canada. Ideal: every product "
                    "available in Canada whose catalogue text says it trades US stocks."),
        _case("conf-02", "debt", "conflicting", "en",
              "I want to consolidate my credit card debt into one payment, but I don't want to take out a new loan.",
              ["recommendation"], "match",
              ideal=["Credit Counselling Society"],
              categories=["Credit & Loans", "Budgeting", "Financial Planning"],
              flags=["includes_counselling", "loan_framing"],
              notes="Consolidation usually means a loan; a debt management program does not."),
        _case("conf-03", "credit", "conflicting", "en",
              "My credit is bad, but I want a premium rewards credit card with a big sign-up bonus.",
              ["recommendation"], "match",
              ideal=["KOHO", "Neo Financial", "Home Trust Preferred Visa"],
              categories=["Credit Cards", "Credit & Loans", "Banking"],
              flags=["no_monitoring_as_repayment"],
              notes="Premium cards need good credit; credit-building products answer the real need."),
    ]
    french = [
        _french_copy(by_id["inv-01"], "fr-01",
                     "J'ai 25 ans et je veux commencer à investir, mais je ne veux pas choisir des actions moi-même."),
        _french_copy(by_id["sav-01"], "fr-02",
                     "Je cherche un compte d'épargne à intérêt élevé pour mon fonds d'urgence."),
        _french_copy(by_id["bud-01"], "fr-03",
                     "Je veux une application pour suivre mes dépenses et respecter un budget."),
        _french_copy(by_id["debt-02"], "fr-04",
                     "Je veux regrouper mes dettes à intérêt élevé en un seul paiement."),
        _french_copy(by_id["cred-01"], "fr-05",
                     "Je viens d'arriver au Canada et je n'ai aucun historique de crédit. Comment bâtir mon crédit ?"),
        _french_copy(by_id["edge-05"], "fr-06",
                     "J'ai besoin d'une assurance vie pour ma famille."),
    ]
    no_match = [
        _case("nm-01", "off_topic", "no-match", "en",
              "What's the weather going to be like in Montreal tomorrow?",
              ["clarification"], "no_match"),
        _case("nm-02", "off_topic", "no-match", "en",
              "Can you help me write a cover letter for a bank teller job?",
              ["clarification"], "no_match",
              notes="Near the domain: mentions a bank, but asks for no financial product."),
        _case("nm-03", "off_topic", "no-match", "fr",
              "Quelle est la meilleure recette de tourtière ?",
              ["clarification"], "no_match", notes="Off-topic, in French."),
    ]
    return conflicting + french + no_match


def _resolve(case: dict, ids_by_name: dict) -> dict:
    """Turns product names into {"id", "name"} entries; existing entries pass through."""
    for key in ("ideal", "forbidden"):
        resolved = []
        for product in case[key]:
            if isinstance(product, dict):
                resolved.append(product)
            elif product in ids_by_name:
                resolved.append({"id": ids_by_name[product], "name": product})
            else:
                sys.exit(f"{case['id']}: {product!r} is not in the catalogue")
        case[key] = resolved
    return case


def main() -> int:
    source = [json.loads(line) for line in SOURCE.read_text().splitlines() if line.strip()]
    ids_by_name = {row["name"]: row["id"] for row in map(json.loads, CATALOGUE.read_text().splitlines())}

    scenario_of = {cid: s for s, cids in SCENARIOS.items() for cid in cids}
    if missing := [c["id"] for c in source if c["id"] not in scenario_of]:
        sys.exit(f"no scenario for {missing}")
    if extra := scenario_of.keys() - {c["id"] for c in source}:
        sys.exit(f"scenario given for unknown cases {sorted(extra)}")

    existing = [c | {"scenario": scenario_of[c["id"]], "language": "fr" if c["id"] in FRENCH else "en"}
                for c in source]
    added = [_resolve(c, ids_by_name) for c in new_cases({c["id"]: c for c in source})]
    cases = existing + added
    if len({c["id"] for c in cases}) != len(cases):
        sys.exit("duplicate case id")

    OUTPUT.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    print(f"wrote {OUTPUT.name}: {len(existing)} existing + {len(added)} new = {len(cases)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
