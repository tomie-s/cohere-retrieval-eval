# Results

Every file here except this one is written by `python scripts/export_results.py`, from the latest saved
run of each setup. It makes no API calls. The runs are in `runs/`, which is not in the repository, so the
command works only where they were made. Do not edit the files by hand.

| File | What is in it |
| --- | --- |
| `results.json` | Everything below in one file, with the breakdowns by scenario and language |
| `retrieval.csv` | Retrieval variants A to D, one row each: hits, MRR, latency, cost |
| `generation.csv` | The agent setups, one row per run: every check, tokens and cost per successful request |
| `by_group.csv` | Counts by scenario and language, one per row |
| `by_use_case.csv` | The agent setups on clear, ambiguous and safety-sensitive requests, with time and cost. The kinds overlap, so do not add them up |
| `retrieval_by_variant.png` | Requests with a correct product in the first 1, 3 or 5 results |
| `generation_by_scenario.png` | Requests that passed every check, by scenario |
| `quality_latency_cost.png` | Quality against response time, with the cost where it is known |

- **An empty cost means unknown, not zero.** Cohere does not publish prices for the models used.
- **Runs:** Haiku has 3, every Command setup has 1.
- **Agent results use the reviewed checks** (see [docs/generation.md](../docs/generation.md#review-of-the-checks)).
- **Retrieval latency is an estimate** that adds up separately timed steps
  (see [docs/latency_and_cost.md](../docs/latency_and_cost.md)). The two timing runs were made just
  before their code was committed, so the command prints a warning about them.
