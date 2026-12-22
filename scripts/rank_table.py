"""Prints a Markdown table of the first correct rank per case, one column per run.

Usage (from the repo root, with the venv active):
    python scripts/rank_table.py a_baseline b_cohere_embed c_voyage_rerank d_cohere_stack
    python scripts/rank_table.py --disagree a_baseline b_cohere_embed    # only cases whose ranks differ

Each argument is a run folder, or an experiment name meaning its latest run.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.compare import CompareError, rank_table, resolve_run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--disagree", action="store_true", help="Only cases whose rank differs between runs.")
    args = parser.parse_args()
    try:
        table = rank_table([resolve_run(r) for r in args.runs])
    except CompareError as error:
        raise SystemExit(str(error)) from None

    for run in table["runs"]:
        if run["dirty"]:
            print(f"WARNING: {run['run']} was made from uncommitted code. Do not report it.", file=sys.stderr)
    rows = table["rows"]
    disagree = [r for r in rows if len(set(r["ranks"])) > 1]
    print("| Case | Scenario | Language | " + " | ".join(r["experiment"] for r in table["runs"]) + " |")
    print("| --- " * (3 + len(table["runs"])) + "|")
    for r in disagree if args.disagree else rows:
        ranks = " | ".join(str(rank or "miss") for rank in r["ranks"])
        print(f"| {r['id']} | {r['scenario']} | {r['language']} | {ranks} |")
    print(f"\nRanks differ on {len(disagree)} of {len(rows)} cases. "
          f"Every run misses {sum(not any(r['ranks']) for r in rows)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
