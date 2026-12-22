"""Times one embedding request per query, uncached, for a config without a reranker.

Usage (from the repo root, with the venv active):
    python scripts/measure_latency.py configs/a_baseline.yaml --allow-paid
    python scripts/measure_latency.py configs/b_cohere_embed.yaml --allow-paid

Makes one request per retrieval case plus one warm-up. Then run scripts/latency_report.py.
"""

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.config import RetrievalConfig, load_config  # noqa: E402
from retrieval_eval.latency import LatencyError, measure_queries  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--allow-paid", action="store_true", help="Required: every query is a paid API call.")
    args = parser.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")  # shows every retry
    config = load_config(args.config)
    if not isinstance(config, RetrievalConfig):
        raise SystemExit(f"{args.config} is not a retrieval config")
    try:
        run_dir = measure_queries(config, args.config, allow_paid=args.allow_paid)
    except LatencyError as error:
        raise SystemExit(str(error)) from None
    print(f"{config.name}: timed queries saved in {run_dir.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
