"""Prints latency per query, and billed units and cost per 1,000 queries, for variants A to D.

Usage (from the repo root, with the venv active):
    python scripts/latency_report.py

Uses the latest query-latency run of each embedder (scripts/measure_latency.py) and the rerank
durations saved in the latest run of each reranked variant. Makes no API calls.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.compare import CompareError, resolve_run  # noqa: E402
from retrieval_eval.config import CONFIGS_DIR, RetrievalConfig, load_config, load_prices  # noqa: E402
from retrieval_eval.latency import STEP, LatencyError, variant_report  # noqa: E402

# Variant, its config, and the config whose embedder timings it shares.
VARIANTS = (
    ("A", "a_baseline", "a_baseline"),
    ("B", "b_cohere_embed", "b_cohere_embed"),
    ("C", "c_voyage_rerank", "a_baseline"),
    ("D", "d_cohere_stack", "b_cohere_embed"),
)


def ms(s: dict | None) -> str:
    return "none" if s is None else " / ".join(f"{s[k] * 1000:,.0f}" for k in ("median", "p95", "max"))


def usd(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.5f}"


def main() -> int:
    prices = load_prices()
    reports = []
    try:
        for letter, name, embed_name in VARIANTS:
            config = load_config(CONFIGS_DIR / f"{name}.yaml")
            assert isinstance(config, RetrievalConfig)
            latency_run = resolve_run(f"{embed_name}_{STEP}")
            rerank_run = resolve_run(name) if config.reranker else None
            print(f"{letter}: {latency_run.name}" + (f" + {rerank_run.name}" if rerank_run else ""), file=sys.stderr)
            reports.append((letter, variant_report(config, latency_run, rerank_run, prices)))
    except (CompareError, LatencyError) as error:
        raise SystemExit(str(error)) from None

    print("Milliseconds per query: median / 95th percentile / slowest\n")
    print("| Variant | Embed query | Local search | Rerank | Total |\n| --- | --- | --- | --- | --- |")
    for letter, r in reports:
        print(f"| {letter} | {ms(r['embed'])} | {ms(r['search'])} | {ms(r['rerank'])} | {ms(r['total'])} |")
    print(f"\nPer 1,000 queries (prices checked {prices['checked']})\n")
    print("| Variant | Model | Billed units | Cost |\n| --- | --- | --- | --- |")
    for letter, r in reports:
        for part in r["per_1000"]:
            units = ", ".join(f"{n:,.0f} {u.replace('_', ' ')}" for u, n in part["units"].items())
            print(f"| {letter} | {part['model']} | {units} | {usd(part['usd'])} |")
    print(f"\n{reports[0][1]['queries']} queries. Embedding retries: "
          + ", ".join(f"{letter} {r['embed_retries']}" for letter, r in reports[:2]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
