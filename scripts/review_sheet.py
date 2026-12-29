"""Makes a blind sheet for scoring answers by hand, then matches the scores to the models. No API calls.

Usage (from the repo root, with the venv active):
    python scripts/review_sheet.py            # write reviews/generation_scores.md (never overwrites it)
    python scripts/review_sheet.py --reveal   # after scoring: scores per model

The sheet has 5 requests, each with one answer from Claude Haiku (run 1) and one from Cohere Command
(tool call forced, citations off) as answers A and B. The requests and the order of the answers are
drawn with a fixed seed, so --reveal can work out which model wrote which. It stops if the saved runs no
longer give the same sheet, because the scores could then go to the wrong model.
"""

import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.cases import load_cases  # noqa: E402
from retrieval_eval.config import CONFIGS_DIR, REPO_ROOT, GenerationConfig, load_config  # noqa: E402
from retrieval_eval.generation_compare import finished_runs, load_run  # noqa: E402
from retrieval_eval.generation_runner import load_all_tools  # noqa: E402

SHEET = REPO_ROOT / "reviews" / "generation_scores.md"
SEED = 17
REQUESTS = 5
CRITERIA = ("products", "explanation")
SOURCES = (("e_generation", "claude-haiku-5-5"), ("e_generation_required_no_citations", "command-a-03-2025"))

INTRO = """# Hand scores: recommendation quality

Score each answer before running `python scripts/review_sheet.py --reveal`. Replace each `_` with 0, 1 or 2.

- **products**: do the products meet the request? 0 = no, 1 = partly, or with clear misses, 2 = yes
- **explanation**: would it help the user compare them, and does it match the catalogue text?
  0 = no, 1 = partly, 2 = yes
"""


def load() -> tuple[dict[str, dict], dict[str, dict], dict[str, dict[str, dict]]]:
    answers, config = {}, None
    for name, model in SOURCES:
        config = load_config(CONFIGS_DIR / f"{name}.yaml")
        assert isinstance(config, GenerationConfig)
        [generator] = [g for g in config.generators if g.model == model]
        answers[model] = load_run(finished_runs(config, generator)[0])
    assert config is not None
    return ({c["id"]: c for c in load_cases(config.dataset.cases)}, load_all_tools(config.dataset.catalogue), answers)


def draw(cases: dict[str, dict], answers: dict[str, dict[str, dict]]) -> list[tuple[str, list[str]]]:
    """Case ids, each with the models in the order their answers are shown. Only cases that call for a
    recommendation and got one from both models."""
    rng = random.Random(SEED)
    eligible = [cid for cid, c in cases.items() if c["scored"] and c["expect"] == ["recommendation"] and c["ideal"]
                and all((rows[cid]["response"] or {}).get("type") == "recommendation" for rows in answers.values())]
    return [(cid, rng.sample(sorted(answers), len(answers))) for cid in rng.sample(eligible, REQUESTS)]


def sheet(cases: dict[str, dict], catalogue: dict[str, dict], answers: dict[str, dict[str, dict]]) -> str:
    parts = [INTRO]
    for n, (cid, order) in enumerate(draw(cases, answers), 1):
        turns = "\n".join(f"> **{t['role']}:** {t['content']}" for t in cases[cid]["turns"])
        parts.append(f"\n## Request {n} ({cid})\n\n{turns}\n")
        for letter, model in zip("AB", order, strict=True):
            response = answers[model][cid]["response"]
            parts.append(f"\n### {n}{letter}\n\n{response['explanation']}\n")
            for tool in response["tools"]:
                row = catalogue[tool["id"]]
                parts.append(f"- **{tool['name']}**: {tool['why']}\n"
                             f"  <details><summary>catalogue text</summary>{row['tagline']} {row['description']}</details>")
            parts.append("\n" + "\n".join(f"{n}{letter} {criterion}: _" for criterion in CRITERIA) + "\n")
    return "\n".join(parts)


def check_same_answers(text: str, expected: str) -> None:
    """expected: the sheet as the saved runs give it now, with no scores."""
    if re.sub(r"^(\d[AB] \w+): [012][ \t]*$", r"\1: _", text, flags=re.MULTILINE) != expected:
        raise SystemExit("the saved runs no longer give this sheet (or its text was edited), so the scores cannot be matched")


def reveal(text: str, order: list[tuple[str, list[str]]]) -> dict[str, dict[str, list[int]]]:
    scores = {model: {criterion: [] for criterion in CRITERIA} for model in order[0][1]}
    for n, (_, models) in enumerate(order, 1):
        for letter, model in zip("AB", models, strict=True):
            for criterion in CRITERIA:
                match = re.search(rf"^{n}{letter} {criterion}: ([012])\s*$", text, re.MULTILINE)
                if not match:
                    raise SystemExit(f"{n}{letter} {criterion} is not scored yet (0, 1 or 2)")
                scores[model][criterion].append(int(match[1]))
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reveal", action="store_true")
    args = parser.parse_args()
    cases, catalogue, answers = load()
    if args.reveal:
        text = SHEET.read_text()
        check_same_answers(text, sheet(cases, catalogue, answers))
        for model, scores in reveal(text, draw(cases, answers)).items():
            print(model)
            for criterion, values in scores.items():
                print(f"  {criterion}: {sum(values)} of {2 * len(values)} ({', '.join(map(str, values))})")
        return 0
    if SHEET.exists():
        raise SystemExit(f"{SHEET.relative_to(REPO_ROOT)} already exists; it may hold scores, so it is not overwritten")
    SHEET.parent.mkdir(exist_ok=True)
    SHEET.write_text(sheet(cases, catalogue, answers))
    print(f"wrote {SHEET.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
