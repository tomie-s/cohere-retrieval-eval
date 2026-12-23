"""Runs a generation config: every case through the agent loop, for each repeat. Every run is paid.

Usage (from the repo root, with the venv active):
    python scripts/run_generation.py configs/e_engine_parity.yaml --allow-paid --cases inv-01 amb-01
    python scripts/run_generation.py configs/e_engine_parity.yaml --allow-paid

--cases runs only those cases, once, as a smoke test. --model picks one of the config's generators.
"""

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.config import GenerationConfig, load_config  # noqa: E402
from retrieval_eval.generation_runner import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--allow-paid", action="store_true", help="Required: every run makes paid model calls.")
    parser.add_argument("--model", help="Run only this generator from the config.")
    parser.add_argument("--cases", nargs="+", metavar="ID", help="Run only these cases, once.")
    args = parser.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")  # shows every retry
    config = load_config(args.config)
    if not isinstance(config, GenerationConfig):
        print(f"{args.config} is not a generation config")
        return 1
    generators = [g for g in config.generators if args.model in (None, g.model)]
    if not generators:
        print(f"{args.model} is not in {args.config}")
        return 1
    if not args.allow_paid:
        print("Every generation run makes paid model calls. Re-run with --allow-paid.")
        return 1

    for repeat in range(1, 2 if args.cases else config.runs + 1):
        for generator in generators:
            run_dir, s = run(config, args.config, generator, repeat, only=set(args.cases) if args.cases else None,
                             progress=lambda line: print(f"  {line}", flush=True))
            print(f"{generator.model} run {repeat}: {s['cases']} cases, run folder {run_dir.name}")
            for name, c in s["checks"].items():
                print(f"  {name:<9} {c['passed']} of {c['of']}")
            print(f"  category precision {s['category_precision']}")
            for cid, labels in s["failures"].items():
                print(f"  failed {cid}: {'; '.join(labels)}")
            print(f"  usage: {s['usage']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
