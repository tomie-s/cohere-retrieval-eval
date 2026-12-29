"""Regenerates every file in results/ from the latest saved runs: results.json, three CSV files and the
charts. Free: no API calls.

Usage (from the repo root, with the venv active):
    python scripts/export_results.py
    python scripts/export_results.py --out /tmp/results   # write somewhere else, for example to compare

The runs are in runs/, which is not in the repository, so this works only where they were made.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.charts import write_charts  # noqa: E402
from retrieval_eval.compare import CompareError as RetrievalCompareError  # noqa: E402
from retrieval_eval.config import REPO_ROOT  # noqa: E402
from retrieval_eval.generation_compare import CompareError as GenerationCompareError  # noqa: E402
from retrieval_eval.latency import LatencyError  # noqa: E402
from retrieval_eval.results import collect, write_files  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()
    try:
        results = collect()
    except (RetrievalCompareError, GenerationCompareError, LatencyError) as error:
        raise SystemExit(str(error)) from None
    for run in sorted({run for row in results["retrieval"] + results["generation"] for run in row["uncommitted_code"]}):
        print(f"WARNING: {run} was made from uncommitted code", file=sys.stderr)
    for path in write_files(results, args.out) + write_charts(results, args.out):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
