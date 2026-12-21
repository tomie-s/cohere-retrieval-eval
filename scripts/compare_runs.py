"""Compares two retrieval runs case by case.

Usage (from the repo root, with the venv active):
    python scripts/compare_runs.py runs/<run A> runs/<run B>
    python scripts/compare_runs.py a_baseline b_cohere_embed    # latest run of each experiment
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.compare import compare  # noqa: E402
from retrieval_eval.manifest import RUNS_DIR  # noqa: E402


def resolve(arg: str) -> Path:
    """A run folder, or an experiment name meaning its latest full run (not a step run)."""
    path = Path(arg)
    if path.is_dir():
        return path
    runs = sorted(p for p in RUNS_DIR.glob(f"*_{arg}") if (p / "results.jsonl").exists())
    if not runs:
        raise SystemExit(f"no run folder or completed run of experiment {arg!r}")
    return runs[-1]


def rank(r: int | None) -> str:
    return str(r) if r else "miss"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--json", action="store_true", help="Print the full comparison as JSON.")
    args = parser.parse_args()

    c = compare(resolve(args.a), resolve(args.b))
    if args.json:
        print(json.dumps(c, indent=2))
        return 0
    a, b = c["a"]["experiment"], c["b"]["experiment"]
    print(f"A = {a} ({c['a']['run']})\nB = {b} ({c['b']['run']})")
    for side in ("a", "b"):
        if c[side]["dirty"]:
            print(f"WARNING: run {side.upper()} was made from uncommitted code. Do not report it.")
    print(f"\n{len(c['rank_changed'])} of {c['match_cases']} cases changed first correct rank: "
          f"B better on {c['b_better']}, A better on {c['a_better']}")
    for row in c["rank_changed"]:
        print(f"  {row['id']:<9} {row['scenario']:<12} {row['language']}  A {rank(row['a_rank']):>4} -> B "
              f"{rank(row['b_rank']):>4}  ({row['better'].upper()} better)")
    for k in (1, 3, 5):
        d = c[f"hit@{k}_discordant"]
        print(f"hit@{k}: only A {len(d['only_a'])} {d['only_a']}, only B {len(d['only_b'])} {d['only_b']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
