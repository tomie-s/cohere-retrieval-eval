"""Paired, case-by-case comparison of two retrieval runs over the same cases. With 37 scored
cases, one case is about 2.7 points, so the totals alone hide how many cases actually moved:
this lists every case whose first correct rank changed, and which variant it favours.
`rank_table` lines up any number of runs instead, one row per case."""

import json
from pathlib import Path

from retrieval_eval.manifest import RUNS_DIR
from retrieval_eval.metrics import HIT_KS, label

MISS = 99  # sorts a miss (no correct tool in the top k) below every rank


class CompareError(ValueError):
    pass


def resolve_run(arg: str, runs_dir: Path = RUNS_DIR) -> Path:
    """A run folder, or an experiment name meaning its latest full run (not a step run)."""
    path = Path(arg)
    if path.is_dir():
        return path
    runs = sorted(p for p in runs_dir.glob(f"*_{arg}") if (p / "results.jsonl").exists())
    if not runs:
        raise CompareError(f"no run folder or completed run of experiment {arg!r}")
    return runs[-1]


def load_run(run_dir: Path) -> tuple[dict, dict[str, dict]]:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    results = {r["id"]: r for r in map(json.loads, (run_dir / "results.jsonl").read_text().splitlines())}
    return manifest, results


def compare(a_dir: Path, b_dir: Path) -> dict:
    a_manifest, a = load_run(a_dir)
    b_manifest, b = load_run(b_dir)
    if a_manifest["dataset"]["cases"]["sha256"] != b_manifest["dataset"]["cases"]["sha256"]:
        raise CompareError("the two runs scored different case files, so they cannot be paired")

    match = sorted(i for i, r in a.items() if r["retrieval"] == "match")
    changed = []
    for case_id in match:
        ra, rb = a[case_id]["scores"]["first_rank"], b[case_id]["scores"]["first_rank"]
        if ra != rb:
            changed.append({
                "id": case_id,
                "scenario": label(a[case_id], "scenario"),
                "language": label(a[case_id], "language"),
                "a_rank": ra,
                "b_rank": rb,
                "better": "b" if (rb or MISS) < (ra or MISS) else "a",
            })

    def discordant(k: int) -> dict:
        only_a = [i for i in match if a[i]["scores"][f"hit@{k}"] and not b[i]["scores"][f"hit@{k}"]]
        only_b = [i for i in match if b[i]["scores"][f"hit@{k}"] and not a[i]["scores"][f"hit@{k}"]]
        return {"only_a": only_a, "only_b": only_b}

    return {
        "a": {"run": a_dir.name, "experiment": a_manifest["experiment"], "dirty": a_manifest["git"]["dirty"]},
        "b": {"run": b_dir.name, "experiment": b_manifest["experiment"], "dirty": b_manifest["git"]["dirty"]},
        "match_cases": len(match),
        "rank_changed": changed,
        "b_better": sum(c["better"] == "b" for c in changed),
        "a_better": sum(c["better"] == "a" for c in changed),
        **{f"hit@{k}_discordant": discordant(k) for k in HIT_KS},
    }


def rank_table(run_dirs: list[Path]) -> dict:
    """First correct rank of every match case in every run (None is a miss), in run order."""
    loaded = [load_run(d) for d in run_dirs]
    if len({m["dataset"]["cases"]["sha256"] for m, _ in loaded}) != 1:
        raise CompareError("the runs scored different case files, so they cannot be lined up")
    first = loaded[0][1]
    return {
        "runs": [{"run": d.name, "experiment": m["experiment"], "dirty": m["git"]["dirty"]}
                 for d, (m, _) in zip(run_dirs, loaded, strict=True)],
        "rows": [
            {
                "id": case_id,
                "scenario": label(r, "scenario"),
                "language": label(r, "language"),
                "ranks": [results[case_id]["scores"]["first_rank"] for _, results in loaded],
            }
            for case_id, r in first.items() if r["retrieval"] == "match"
        ],
    }
