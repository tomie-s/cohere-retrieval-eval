# Cohere API Retrieval Evaluation

[![CI](https://github.com/tomie-s/cohere-retrieval-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/tomie-s/cohere-retrieval-eval/actions/workflows/ci.yml)

Does Cohere improve an AI agent that already works? The Dascet AI Engine helps Canadians find financial
products, using Voyage embeddings for search and Claude Haiku as the agent. This project swaps in
Cohere's Embed, Rerank and Command models one at a time, on the same requests with the same checks.

**Answer:**

- **Search:** Cohere Embed put a correct product first more often than Voyage (23 of 37 requests against 19). All of that gain is in French. In the top 5 they tie.
- **Reranking:** Cohere Rerank helped Voyage's order but not Cohere Embed's, and it ignored limits such as "no new loan".
- **Agent:** Claude Haiku was clearly stronger than Cohere Command, passing every check on 50 of 54 requests against 35 for Command's best setup.
- **Recommendation:** keep Haiku, and try Cohere Embed for French. The two have not been run together yet.

The set is small, so a difference of one or two requests is within noise.

## Results

### Search: variants A to D

37 requests with a known correct product, searched over a catalogue of 205.

| Variant | Embeddings | Rerank | Correct first (hit@1) | In top 3 (hit@3) | In top 5 (hit@5) | MRR | Median time | Cost per 1,000 queries |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Baseline | Voyage voyage-3-lite | none | 19 of 37 | 31 of 37 | 33 of 37 | 0.661 | 153 ms | $0.0004 |
| B. Cohere Embed | embed-v4.0 | none | 23 of 37 | 32 of 37 | 33 of 37 | 0.740 | 192 ms | unknown |
| C. Voyage + rerank | Voyage voyage-3-lite | rerank-v3.5 | 24 of 37 | 32 of 37 | 32 of 37 | 0.752 | 496 ms | unknown |
| D. Cohere stack | embed-v4.0 | rerank-v3.5 | 20 of 37 | 31 of 37 | 31 of 37 | 0.680 | 459 ms | unknown |

MRR averages 1 divided by the rank of the first correct product, so higher is better. Times are
estimates that add up separately timed steps.

![Requests with a correct product in the first 1, 3 or 5 results, for variants A to D](results/retrieval_by_variant.png)

### Agent: Claude Haiku against Cohere Command

54 scored requests, with the same prompt, tools and search (the engine's own Voyage search). Command was
also run with two settings changed, after its defaults did poorly.

| Setup | Passed every check | Right type of answer | Ideal product recommended | Median model time | Cost per success |
| --- | --- | --- | --- | --- | --- |
| Haiku (3 runs) | 50 / 50 / 50 of 54 | 54 / 54 / 54 of 54 | 35 / 35 / 35 of 37 | 4.6 s | about $0.0009 |
| Command, default | 24 of 54 | 31 of 54 | 14 of 37 | 7.4 s | unknown |
| Command, tool call forced | 27 of 54 | 38 of 54 | 18 of 37 | 5.3 s | unknown |
| Command, forced, citations off | 35 of 54 | 52 of 54 | 25 of 37 | 3.7 s | unknown |

![Requests that passed every check, by scenario, for Haiku and three Command setups](results/generation_by_scenario.png)

### Why

- **French made the difference in search.** Cohere Embed ranked a correct product first in 5 of 7 French requests, Voyage in 1 of 7. In English they tie at 18 of 30.
- **The reranker missed what the user ruled out.** Asked to consolidate debt without a new loan, it returned only loans and lines of credit.
- **Command's defaults did not suit this agent.** It often replied in text instead of calling a tool, and citation markup replaced product IDs.
- **What remains is mostly short search queries.** Command recommended an ideal product whenever its search returned one (25 of 25), but its queries averaged 5 words to Haiku's 12, and in 12 of 37 requests they returned none.

### Limitations

- **Small dataset from one domain.** One request is 2 to 3 percentage points, and only 7 of the search requests are French.
- **Run-to-run variation is only known for Haiku.** Each Command setup and each search variant has one run.
- **Not a level field for Command.** Its best settings were chosen on these same requests, which flatters it. The prompt was written for Claude, which may favour Haiku.
- **One person wrote the labels**, and the automatic checks were corrected after reading the responses.
- **Unknown costs.** Cohere publishes no price for the models used, so this project cannot say which is cheaper.

### Read more

| Page | What it covers |
| --- | --- |
| [Recommendations](docs/recommendations.md) | Which setup for which kind of request, and next steps |
| [Error analysis](docs/error_analysis.md) | Where the search variants disagree, and why |
| [Agent comparison](docs/generation.md) | Haiku and Command in detail, with answers scored by hand |
| [Latency and cost](docs/latency_and_cost.md) | How the times and costs were measured |
| [Sovereignty scorecard](docs/sovereignty_scorecard.md) | Where data goes with each API and with a private Cohere deployment |
| [Methodology](docs/methodology.md) | How requests were chosen, labelled and scored |
| [Agent port](docs/agent_port.md) | Checking the Python agent against the original TypeScript one |
| [Results files](results/README.md) | The numbers as JSON and CSV |

## How it works

- **Baseline first.** Variant A had to reproduce the engine's recorded result (a correct product in the top 5 for 25 of 28 requests) before anything else was compared. It matched case by case.
- **Search.** Every variant takes the top 5 products, then drops any not available in Canada, as the engine does. C and D choose their 5 by reranking the top 20.
- **Agent.** The loop is a Python port of the engine's. Automatic checks cover the type of answer, the products named, wording, and safety rules.
- **Records.** Every run saves its models, prompt hash, dataset version, commit and prices.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime packages plus pyright
cp .env.example .env   # then add your keys
python scripts/check_cohere_key.py
```

Checks (offline, free; CI runs both on every push, with no API keys):

```bash
pytest -m "not live"   # tests that make no paid API calls
pyright                # type check
```

## Reproduce

The saved runs are not in the repository, so reproducing the results means making the API calls again, with
your own Cohere, Voyage and Anthropic keys. Models can change, so expect small differences.

These runs produce every number in the results. Output goes to `runs/` (gitignored). On a free Cohere
trial key, reranking is limited to 10 calls a minute and all calls to 1,000 a month.

```bash
# Search, variants A to D
python scripts/run_retrieval.py configs/a_baseline.yaml --allow-paid
python scripts/run_retrieval.py configs/b_cohere_embed.yaml --allow-paid
python scripts/run_retrieval.py configs/c_voyage_rerank.yaml --allow-paid
python scripts/run_retrieval.py configs/d_cohere_stack.yaml --allow-paid
python scripts/measure_latency.py configs/a_baseline.yaml --allow-paid      # one timed embedding request per query
python scripts/measure_latency.py configs/b_cohere_embed.yaml --allow-paid

# Agent: Haiku three times, each Command setup once
python scripts/run_generation.py configs/e_generation.yaml --allow-paid --model claude-haiku-5-5
python scripts/run_generation.py configs/e_generation.yaml --allow-paid --model command-a-03-2025 --repeats 1
python scripts/run_generation.py configs/e_generation_required.yaml --allow-paid
python scripts/run_generation.py configs/e_generation_required_no_citations.yaml --allow-paid

# Rebuild results/ from the latest saved runs, no API calls
python scripts/export_results.py
```

Checks against the engine:

```bash
python scripts/run_retrieval.py configs/a_engine_parity.yaml              # its recorded search result, no API calls
python scripts/run_generation.py configs/e_engine_parity.yaml --allow-paid  # 3 runs of the engine's 43 cases
python scripts/check_engine_parity.py                                     # compare them with the engine's saved runs, no API calls
python scripts/replay_engine_loop.py RUN_ID                               # same requests as the engine's own loop? no API calls
```

Looking closer (no API calls, except `--resume`):

```bash
python scripts/compare_runs.py a_baseline b_cohere_embed                  # two search variants, case by case
python scripts/rank_table.py a_baseline b_cohere_embed c_voyage_rerank    # first correct rank per case
python scripts/latency_report.py                                          # latency and cost per variant
python scripts/compare_generation.py configs/e_generation.yaml configs/e_generation_required_no_citations.yaml  # agent setups side by side
python scripts/review_sheet.py                                            # blind sheet for scoring answers by hand
python scripts/run_generation.py configs/e_generation.yaml --allow-paid --resume RUN_ID  # finish a run that stopped early
```

[docs/agent_port.md](docs/agent_port.md) has the result of the check against the engine.

Vectors are cached in `cache/embeddings/` (gitignored), one file per provider, model and
dimension, and rerank results in `cache/rerank/`, so a rerun makes no API calls. Without
`--allow-paid` a run stops before any paid call if a vector or rerank result is missing.

Each tool is embedded as the text built by the template its config names (in
`retrieval_eval/tool_text.py`). The engine's template, `engine-v1.0-buildToolText`, joins the
name, tagline, description, categories, target situations, key features, experience level,
pricing and Canadian availability, one labelled line each.

## Layout

```
retrieval_eval/  library code: interfaces, embedders, rerankers, generators, metrics
configs/         one YAML file per experiment
prompts/         the agent's system prompt and tool definitions, exported from the engine v1.0 tag
data/            catalogue and eval cases from the engine v1.0 tag (sources in data/README.md)
scripts/         entry points and one-off checks
tests/           offline tests; tests that call paid APIs are marked `live`
docs/            recommendations, analysis, methodology, sovereignty scorecard
results/         exported results (JSON and CSV) and charts, regenerated by scripts/export_results.py
reviews/         answers scored by hand
```

## Ground rules

- This repo never changes the engine repo or the live Railway deployment.
- Cohere vectors live in a local cache. The production pgvector table is not touched.
- API keys stay in `.env`, which is gitignored.
- Code may be ported from the Dascet AI Engine (same author), with the source file named in a
  comment. Code adapted from anywhere else credits its source the same way.
- Results are reported as they come out, even if Voyage or Haiku wins.
