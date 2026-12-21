# Cohere API Retrieval Evaluation

Does Cohere's Embed and Rerank improve tool retrieval in the Dascet AI Engine, and how does
Cohere Command compare with Claude Haiku in the agent? Same queries, same metrics, different setups.

**Status:** setup in progress. No experiments have run yet.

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

Checks (offline, free):

```bash
pytest -m "not live"   # tests that make no paid API calls
pyright                # type check
```

## Layout

```
retrieval_eval/  library code: interfaces, embedders, rerankers, generators, metrics
configs/         one YAML file per experiment
data/            catalogue and eval cases from the engine v1.0 tag (sources in data/README.md)
scripts/         entry points and one-off checks
tests/           offline tests; tests that call paid APIs are marked `live`
docs/            methodology, error analysis, sovereignty scorecard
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
