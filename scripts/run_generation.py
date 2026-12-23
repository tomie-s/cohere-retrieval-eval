"""Runs a generation config: every case through the agent loop, for each repeat. Every run is paid.

Usage (from the repo root, with the venv active):
    python scripts/run_generation.py configs/e_engine_parity.yaml --allow-paid --cases inv-01 amb-01
    python scripts/run_generation.py configs/e_engine_parity.yaml --allow-paid

    python scripts/run_generation.py configs/e_generation.yaml --allow-paid --model command-a-03-2025 --repeats 1
    python scripts/run_generation.py configs/e_generation.yaml --allow-paid --resume RUN_ID

--cases runs only those cases, once, as a smoke test. --model picks one of the config's generators.
--repeats picks which of the config's runs to make. --resume finishes a run that stopped early.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.config import GenerationConfig, GeneratorConfig, load_config  # noqa: E402
from retrieval_eval.generation_runner import run  # noqa: E402
from retrieval_eval.manifest import RUNS_DIR  # noqa: E402


def report(name: str, repeat: int, run_dir: Path, s: dict) -> None:
    print(f"{name} run {repeat}: {s['cases']} cases, run folder {run_dir.name}")
    for check, c in s["checks"].items():
        print(f"  {check:<9} {c['passed']} of {c['of']}")
    print(f"  category precision {s['category_precision']}")
    for cid, labels in s["failures"].items():
        print(f"  failed {cid}: {'; '.join(labels)}")
    print(f"  usage: {s['usage']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--allow-paid", action="store_true", help="Required: every run makes paid model calls.")
    parser.add_argument("--model", help="Run only this generator from the config.")
    parser.add_argument("--cases", nargs="+", metavar="ID", help="Run only these cases, once.")
    parser.add_argument("--repeats", nargs="+", type=int, metavar="N", help="Make only these of the config's runs.")
    parser.add_argument("--resume", metavar="RUN_ID", help="Finish this stopped run.")
    args = parser.parse_args()
    if args.resume and (args.cases or args.repeats or args.model):
        parser.error("--resume takes the model and run number from the run it resumes")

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

    def make(generator: GeneratorConfig, repeat: int, only: set[str] | None = None, resume: Path | None = None) -> None:
        run_dir, summary = run(config, args.config, generator, repeat, only=only, resume=resume,
                               progress=lambda line: print(f"  {line}", flush=True))
        report(generator.model, repeat, run_dir, summary)

    if args.resume:
        run_dir = RUNS_DIR / args.resume
        if args.resume.endswith("_partial") or not (run_dir / "manifest.json").exists():
            print(f"{args.resume} is a smoke test or does not exist. Only full runs can be resumed.")
            return 1
        [model] = json.loads((run_dir / "manifest.json").read_text())["models"]
        generator = next((g for g in config.generators if g.model == model["model"]), None)
        if generator is None:
            print(f"{model['model']} is not in {args.config}")
            return 1
        try:
            make(generator, int(run_dir.name.rsplit("_run", 1)[1]), resume=run_dir)
        except ValueError as error:  # something changed since the run started
            print(error)
            return 1
        return 0
    repeats = [1] if args.cases else args.repeats or range(1, config.runs + 1)
    if not set(repeats) <= set(range(1, config.runs + 1)):
        print(f"{args.config} has runs 1 to {config.runs}")
        return 1
    for repeat in repeats:
        for generator in generators:
            make(generator, repeat, only=set(args.cases) if args.cases else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
