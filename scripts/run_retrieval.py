"""Runs one retrieval experiment config and prints its summary.

Usage (from the repo root, with the venv active):
    python scripts/run_retrieval.py configs/a_engine_parity.yaml
    python scripts/run_retrieval.py configs/a_baseline.yaml --allow-paid

Without --allow-paid the run uses cached vectors and rerank results only, and stops if any are
missing.
"""

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.config import RetrievalConfig, load_config  # noqa: E402
from retrieval_eval.runner import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--allow-paid", action="store_true", help="Embed or rerank what is not cached (paid API calls).")
    args = parser.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")  # shows every retry
    config = load_config(args.config)
    if not isinstance(config, RetrievalConfig):
        print(f"{args.config} is not a retrieval config")
        return 1

    run_dir, s = run(config, args.config, allow_paid=args.allow_paid)
    print(f"{config.name}: {s['match_cases']} match cases, run folder {run_dir.name}")
    for k in (1, 3, 5):
        h = s[f"hit@{k}"]
        print(f"  hit@{k}: {h['count']} of {h['of']} ({h['rate']})")
    print(f"  MRR: {s['mrr']}   recall@5: {s['recall@5']}   category precision@5: {s['category_precision@5']}")
    print(f"  misses@5: {', '.join(s['misses@5']) or 'none'}")
    print(f"  no-match: {s['no_match']}")
    if r := s.get("candidate_recall"):
        print(f"  correct tool in the top {r['candidates']} candidates: {r['count']} of {r['of']}")
    for field in ("by_scenario", "by_language"):
        print(f"  {field.replace('_', ' ')}:")
        for value, g in s[field].items():
            print(f"    {value:<12} hit@1 {g['hit@1']} of {g['cases']}, hit@5 {g['hit@5']} of {g['cases']}, MRR {g['mrr']}")
    print(f"  API usage: {s['usage']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
