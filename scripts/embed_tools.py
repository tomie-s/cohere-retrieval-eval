"""Embeds the catalogue's approved tools as documents for one retrieval config and caches the
vectors in cache/embeddings/, so every later run over them is free.

Usage (from the repo root, with the venv active):
    python scripts/embed_tools.py configs/b_cohere_embed.yaml               # cache check only
    python scripts/embed_tools.py configs/b_cohere_embed.yaml --allow-paid  # embed what is missing
"""

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.config import RetrievalConfig, load_config  # noqa: E402
from retrieval_eval.runner import embed_tools  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--allow-paid", action="store_true", help="Embed uncached tool texts (paid API calls).")
    args = parser.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")  # shows every retry
    config = load_config(args.config)
    if not isinstance(config, RetrievalConfig):
        print(f"{args.config} is not a retrieval config")
        return 1

    run_dir, s = embed_tools(config, args.config, allow_paid=args.allow_paid)
    e = config.embedder
    print(f"{e.provider} {e.model}: {s['tools']} tools at {s['dimension']} dimensions, run folder {run_dir.name}")
    print(f"  vectors: {s['source']}")
    print(f"  API usage: {s['usage']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
