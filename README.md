# Cohere API Retrieval Evaluation

[![CI](https://github.com/tomie-s/cohere-retrieval-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/tomie-s/cohere-retrieval-eval/actions/workflows/ci.yml)

Does Cohere's Embed and Rerank improve tool retrieval in the Dascet AI Engine, and how does
Cohere Command compare with Claude Haiku in the agent? Same queries, same metrics, different setups.

**Status:** variants A to D measured (variant A reproduces the engine's hit@5 of 25 of 28
case by case). [docs/error_analysis.md](docs/error_analysis.md) covers where they disagree and why,
and [docs/latency_and_cost.md](docs/latency_and_cost.md) what each one costs.
[docs/generation.md](docs/generation.md) has the provisional comparison of Claude Haiku and Cohere
Command in the agent, with checks corrected after a review of the responses and 10 answers scored
by hand. [docs/sovereignty_scorecard.md](docs/sovereignty_scorecard.md) compares how much control
over data and model the Anthropic API, the Cohere API and a private Cohere deployment give.
[docs/recommendations.md](docs/recommendations.md) brings it together: which setup to use for which
kind of request, with limitations and next steps.

## Variants

| Variant | Embeddings | Rerank | Question |
| --- | --- | --- | --- |
| A. Baseline | Voyage voyage-3-lite (512-dim) | None | Where do we stand? Should reproduce hit@5 of 0.89. |
| B. Cohere Embed | embed-v4.0 | None | Does Cohere's embedding beat Voyage on this data? |
| C. Voyage + Rerank | voyage-3-lite | rerank-v3.5 on top-N | Does reranking help, whatever the embedding model? |
| D. Cohere stack | embed-v4.0 | rerank-v3.5 on top-N | Best case for the full Cohere retrieval stack? |
| E. Generation | Any | Any | Cohere Command vs Claude Haiku, same prompts, tools and context. |

**Retrieval metrics:** hit@1, hit@3, hit@5, MRR.
**Generation metrics:** tool selection, clarification accuracy, faithfulness, rule adherence,
latency, cost per request and per successful task.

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

Run a retrieval experiment (output in `runs/`, gitignored):

```bash
python scripts/run_retrieval.py configs/a_engine_parity.yaml           # cached vectors only
python scripts/run_retrieval.py configs/a_baseline.yaml --allow-paid     # embed what is not cached
python scripts/embed_tools.py configs/b_cohere_embed.yaml --allow-paid   # embed and cache the tools only
python scripts/run_retrieval.py configs/c_voyage_rerank.yaml --allow-paid # one rerank call per query, 10 a minute
python scripts/compare_runs.py a_baseline b_cohere_embed                 # case-by-case, latest run of each
python scripts/rank_table.py a_baseline b_cohere_embed c_voyage_rerank   # first correct rank per case, any number of runs
python scripts/measure_latency.py configs/a_baseline.yaml --allow-paid   # time one uncached embedding request per query
python scripts/latency_report.py                                         # latency and cost per variant, no API calls
```

Regenerate the results files and charts in `results/` from the latest saved runs (free):

```bash
python scripts/export_results.py
```

Run the agent (every run makes paid model calls):

```bash
python scripts/run_generation.py configs/e_engine_parity.yaml --allow-paid --cases inv-01 amb-01  # smoke test
python scripts/run_generation.py configs/e_engine_parity.yaml --allow-paid                        # 3 runs of 43 cases
python scripts/check_engine_parity.py                                    # compare them with the engine's saved runs, no API calls
python scripts/replay_engine_loop.py RUN_ID                              # same requests as the engine's own loop? no API calls
python scripts/run_generation.py configs/e_generation.yaml --allow-paid --model command-a-03-2025 --repeats 1  # one model, one run
python scripts/run_generation.py configs/e_generation.yaml --allow-paid --resume RUN_ID   # finish a run that stopped early
python scripts/compare_generation.py configs/e_generation.yaml configs/e_generation_required_no_citations.yaml  # models side by side, no API calls
python scripts/review_sheet.py                                           # blind sheet for scoring answers by hand, no API calls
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
docs/            methodology, error analysis, sovereignty scorecard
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

## Results

To be filled in once the experiments have run.
