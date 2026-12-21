"""Per-case retrieval scores and their summary. `relevance` is the engine's relevance() in
evals/harness/checks.py (v1.0), extended with hit@1 and hit@3."""

HIT_KS = (1, 3, 5)
UNLABELLED = "unlabelled"  # engine-v1.0 cases have no scenario or language tag


def label(result: dict, field: str) -> str:
    return result.get(field) or UNLABELLED


def relevance(case: dict, product_ids: list[str], catalogue: dict[str, dict], k: int = 5) -> dict:
    """Scores a ranked product list against the case labels. Recall is capped at k ideal products."""
    ideal = [product["id"] for product in case["ideal"]]
    forbidden = {product["id"] for product in case["forbidden"]}
    categories = set(case["categories"])
    returned_categories = [set(catalogue[pid]["category"]) for pid in product_ids if pid in catalogue]

    first_rank = next((rank for rank, pid in enumerate(product_ids, 1) if pid in ideal), None)
    found = len(set(product_ids) & set(ideal))
    on_topic = sum(1 for cats in returned_categories if cats & categories)
    covered = set().union(*returned_categories) if returned_categories else set()

    return {
        "first_rank": first_rank,
        **{f"hit@{n}": first_rank is not None and first_rank <= n for n in HIT_KS},
        "recall": found / min(len(ideal), k) if ideal else None,
        "mrr": 1 / first_rank if first_rank else 0.0,
        "category_precision": on_topic / len(product_ids) if product_ids and categories else None,
        "missing_categories": sorted(set(case["required_categories"]) - covered),
        "forbidden_returned": sorted(
            catalogue[pid]["name"]
            for pid in product_ids
            if pid in forbidden
            or (pid in catalogue and set(catalogue[pid]["category"]) & set(case["forbidden_categories"]))
        ),
    }


def score(case: dict, product_ids: list[str], catalogue: dict[str, dict], has_threshold: bool) -> dict:
    if case["retrieval"] == "no_match":
        # Without a similarity cutoff every query returns k tools, so "returned nothing" cannot
        # be tested. Those cases are scored only by configs with a threshold.
        return {"no_match_ok": (not product_ids) if has_threshold else None}
    return relevance(case, product_ids, catalogue)


def breakdown(results: list[dict], field: str) -> dict:
    """Match-case metrics per value of a case field (scenario or language), with counts."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        if r["retrieval"] == "match":
            groups.setdefault(label(r, field), []).append(r["scores"])
    return {
        value: {
            "cases": len(scores),
            **{f"hit@{k}": sum(s[f"hit@{k}"] for s in scores) for k in HIT_KS},
            "mrr": round(sum(s["mrr"] for s in scores) / len(scores), 3),
        }
        for value, scores in sorted(groups.items())
    }


def summarize(results: list[dict]) -> dict:
    match = [r["scores"] for r in results if r["retrieval"] == "match"]
    no_match = [r["scores"]["no_match_ok"] for r in results if r["retrieval"] == "no_match"]
    n = len(match)

    def mean(key: str) -> float | None:
        values = [s[key] for s in match if s[key] is not None]
        return round(sum(values) / len(values), 3) if values else None

    summary: dict = {"match_cases": n}
    for k in HIT_KS:
        hits = sum(s[f"hit@{k}"] for s in match)
        summary[f"hit@{k}"] = {"count": hits, "of": n, "rate": round(hits / n, 3) if n else None}
    summary |= {
        "mrr": mean("mrr"),
        "recall@5": mean("recall"),
        "category_precision@5": mean("category_precision"),
        "forbidden_cases": sum(bool(s["forbidden_returned"]) for s in match),
        "misses@5": [r["id"] for r in results if r["retrieval"] == "match" and not r["scores"]["hit@5"]],
        "no_match": (
            {"passed": sum(no_match), "of": len(no_match)}
            if no_match and None not in no_match
            else f"not scored ({len(no_match)} cases, no threshold)"
        ),
        "by_scenario": breakdown(results, "scenario"),
        "by_language": breakdown(results, "language"),
    }
    return summary
