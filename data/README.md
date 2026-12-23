# Data

Inputs copied from the Dascet AI Engine, plus the eval's own dataset v1 built from them.
Files here are never edited in place. A new version of the dataset gets new files and a new
row below. `tests/test_data.py` fails if any file stops matching its recorded hash.

## Dataset versions

| Version | Cases file | Cases | Built from |
| --- | --- | --- | --- |
| `engine-v1.0` | `cases.jsonl` | 43 | The engine's cases, copied unchanged |
| `v1` | `cases_v1.jsonl` | 55 | `engine-v1.0` plus scenario tags and 12 new cases |

`v1` is built by `scripts/build_cases_v1.py`. How cases are tagged and labelled is in
`docs/methodology.md`.

Engine tag: `v1.0`, commit `cc22ed2a298833d6a71bc0fd69b47d6ece333ded` (2026-11-29).

## Files

| File | Source | How it was copied | SHA-256 (first 12) | Copied on |
| --- | --- | --- | --- | --- |
| `cases.jsonl` | `evals/cases.jsonl` at `v1.0` | `git show v1.0:<path>` | `06352d2fe802` | 2026-12-20 |
| `voyage_query_vectors.json` | `evals/cache/embeddings.json` at `v1.0` | `git show v1.0:<path>` | `ba141fa6ea72` | 2026-12-20 |
| `engine_v1.0/completion-run1.json` | `evals/results/runs/completion-run1.json` at `v1.0` | `git show v1.0:<path>` | `afdc0906dade` | 2026-12-20 |
| `engine_v1.0/regression.json` | `evals/regression.json` at `v1.0` | `git show v1.0:<path>` | `9d0281884268` | 2026-12-20 |
| `engine_v1.0/t2-fix2-run1.json` | `evals/results/runs/t2-fix2-run1.json` at `v1.0` | `git show v1.0:<path>` | `bc4369b4c203` | 2026-12-23 |
| `engine_v1.0/t2-fix2-run2.json` | `evals/results/runs/t2-fix2-run2.json` at `v1.0` | `git show v1.0:<path>` | `5f11f96c2c10` | 2026-12-23 |
| `engine_v1.0/t2-fix2-run3.json` | `evals/results/runs/t2-fix2-run3.json` at `v1.0` | `git show v1.0:<path>` | `380787349b2c` | 2026-12-23 |
| `cases_v1.jsonl` | Built from `cases.jsonl` | `scripts/build_cases_v1.py` | `f85c49a1b039` | 2026-12-20 |
| `catalogue.jsonl` | Supabase table `financial_tools` (live) | `scripts/snapshot_catalogue.py`, read-only | `ac0223a1668b` | 2026-12-20 |
| `voyage_tool_vectors.json` | `financial_tools.embedding` (live) | `scripts/snapshot_catalogue.py`, read-only | `2e62487048a8` | 2026-12-20 |

## What each file is

- **`cases.jsonl`**: the engine's 43 eval cases. 28 expect a match (scored with hit@k and
  MRR), 2 expect no match, and 13 skip retrieval (scored end to end only).
- **`cases_v1.jsonl`**: dataset v1. The 43 engine cases, unchanged except for two added fields
  (`scenario` and `language`), plus 12 new cases: 3 with conflicting constraints, 6 French
  translations of English cases (labels copied), and 3 more no-match cases. 37 expect a match,
  5 expect no match, 13 skip retrieval.
- **`voyage_query_vectors.json`**: the engine's cached voyage-3-lite query vectors (512-dim),
  keyed by `sha256("voyage-3-lite|query|" + query prefix + query)`. Reusing them means the
  Voyage baseline needs no new paid calls.
- **`engine_v1.0/completion-run1.json`**: the engine's last full eval run (2026-11-28,
  commit `05093df`), with per-case results. This is the run that reports retrieval hit@5 of
  0.893 (25 of 28). The variant A reproduction is checked against it.
- **`engine_v1.0/regression.json`**: the engine's accepted retrieval snapshot (also 25 of 28)
  and its reference runs.
- **`engine_v1.0/t2-fix2-run1.json` to `run3.json`**: the three saved Haiku runs that
  `regression.json` names as references (2026-11-17), with the same agent prompt and tool definitions
  as `v1.0`. The Python agent loop is compared with them.
- **`catalogue.jsonl`**: 210 tools, of which 205 are approved. Content fields only. Ratings,
  save counts and logo fields are left out.
- **`voyage_tool_vectors.json`**: the engine's stored voyage-3-lite document vectors (512-dim)
  for the 205 approved tools, keyed by tool id.

## Why the catalogue comes from the live database, not the tag

The engine repo has the `financial_tools` schema and its migrations, but no seed data, so
the catalogue exists only in the database. It was read once on 2026-12-20 (GET requests and
the read-only `match_financial_tools` function only). These checks show it matches the
`v1.0` state:

- The newest `updated_at` in the table is 2026-11-15, before the `v1.0` commit.
- All three catalogue migrations at `v1.0` are reflected in the rows (Trading212 marked not
  available in Canada, the Credit Karma correction, the two tagline rewrites), and the
  rewritten rows have vectors.
- Every product named in `cases.jsonl` exists in the snapshot with the same name.
- Offline search over the snapshot (cosine, threshold 0.45, top 5, Canada-only filter)
  gives the same top-5 list as `completion-run1.json` for all 30 retrieval cases:
  hit@5 of 25 of 28, misses `sav-02`, `debt-04`, `edge-06`.
- The live `match_financial_tools` function returns the same results as the offline search
  for all 30 retrieval queries.
