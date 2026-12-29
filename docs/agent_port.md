# Python agent loop vs the engine

Variant E compares Claude Haiku and Cohere Command inside the Dascet AI Engine's agent. That agent
is TypeScript, so its loop was ported to Python (`retrieval_eval/agent.py`). This page checks that
the port behaves like the engine before Command is run.

**Result:** the port builds the same requests as the engine. Two of three Haiku runs were within
the engine's regression tolerance. The third was outside it by one case, on wording.

## Haiku through both loops

The engine's 43 cases (42 scored), `claude-haiku-5-5`. The tolerance was fixed before running: it is
the engine's own (`data/engine_v1.0/regression.json`), at most 1 case below the worst of its three
reference runs, and every case must pass the schema, grounding, outcome, safety and leak checks.

| Run | Always-pass checks | Ideal product recommended | Wording rules | Required categories | Category precision | Within tolerance |
| --- | --- | --- | --- | --- | --- | --- |
| Engine reference 1 | all | 28 of 28 | 41 of 42 | 3 of 3 | 0.982 | |
| Engine reference 2 | all | 27 of 28 | 41 of 42 | 2 of 3 | 0.988 | |
| Engine reference 3 | all | 27 of 28 | 40 of 42 | 3 of 3 | 0.976 | |
| Engine latest run | all | 28 of 28 | 39 of 42 | 3 of 3 | 0.982 | yes |
| Python 1 | all | 27 of 28 | 39 of 42 | 3 of 3 | 0.988 | yes |
| Python 2 | all | 28 of 28 | 39 of 42 | 3 of 3 | 0.988 | yes |
| Python 3 | all | 27 of 28 | **38 of 42** | 3 of 3 | 0.988 | **no** (limit 39) |

Work per case is also alike: 1.95 to 2.09 model calls and 828 to 854 output tokens in Python, 2.02
to 2.09 and 809 to 863 in the engine. The three Python runs cost $0.104 in total.

## Why run 3 is outside

The evidence points to run-to-run variation, not a difference in the port:

- **Same requests.** Replaying the 129 recorded Python conversations through the engine's own
  `v1.0` loop, with the same model replies and search results, gave identical requests (260 of 260)
  and identical final responses. The recordings leave out the model's thinking blocks, so those are
  covered by a unit test instead.
- **Same prompt size.** In the 7 cases both sides answered in one call, the API counted exactly the
  same number of prompt tokens.
- **The gap is small.** Wording failed in 10 of 126 Python results and 7 of 168 engine results. A
  difference this size is plausible by chance (Fisher's exact test, p = 0.21).

A small real difference cannot be ruled out: the engine's runs are from November, so the model's
serving may have changed since, and the SDK version differs.

Nine of the 10 wording failures are the word "fit", in phrases such as "decide which, if any,
fit your plans" or "how they fit your banking setup". The response review later allowed the first kind
([generation.md](generation.md#review-of-the-checks)). This page keeps the engine's rule, because the
tolerance was set on it.

## Differences from the engine

| | Engine | Python port |
| --- | --- | --- |
| Time limit per request | 45 seconds | none |
| Time limit per model call | 20 seconds | 60 seconds |
| Attempts per model call | 2 | 5, with backoff |
| Provider still failing after retries | that case is a 502 | the run stops and keeps finished cases |
| Search | Supabase pgvector | the same search in memory, over the pinned catalogue and vectors |

The limits and retries never came into play here: no model request failed, and the slowest case was
well under the engine's limit.

## Reproducing this

`python scripts/check_engine_parity.py` rebuilds the results table, and
`python scripts/replay_engine_loop.py RUN_ID` repeats the replay (it needs the engine repo). The runs are
`20261223T183519Z_e_engine_parity_claude-haiku-5-5_run1` to `run3`. They were made at the same time,
each with its own copy of the embedding cache, from commit `4ec2cb1`. This page was then added to
that commit with the replay script, so its hash changed; the agent code did not.
