# Experiment configs

One YAML file per experiment. `retrieval_eval/config.py` loads them and rejects a missing,
misspelled or unknown key before a run starts. A file's `name` must match its file name.

| File | Variant | Embedder | Reranker |
| --- | --- | --- | --- |
| `a_engine_parity.yaml` | A, engine settings | voyage-3-lite | none |
| `a_baseline.yaml` | A | voyage-3-lite | none |
| `b_cohere_embed.yaml` | B | embed-v4.0 | none |
| `c_voyage_rerank.yaml` | C | voyage-3-lite | rerank-v3.5 |
| `d_cohere_stack.yaml` | D | embed-v4.0 | rerank-v3.5 |
| `e_generation.yaml` | E | claude-haiku-5-5 vs command-a-03-2025 | |

`a_engine_parity` reproduces the engine's production search (similarity threshold 0.45,
top 5, Canada-only filter) and must match the engine's recorded result before anything else
is compared. Variants A to D are compared without a threshold, because a similarity cutoff
tuned to one embedding model does not transfer to another.

## Retrieval config

```yaml
name: c_voyage_rerank            # must match the file name
description: ...
kind: retrieval
dataset:
  version: engine-v1.0           # label from data/README.md
  cases: data/cases.jsonl
  catalogue: data/catalogue.jsonl
query_prefix: "..."              # prepended to every query before embedding
document_template: ...           # which tool-to-text template builds the document text
embedder:
  provider: voyage               # voyage, cohere or anthropic
  model: voyage-3-lite
  dimension: 512
reranker:                        # or null for no rerank
  provider: cohere
  model: rerank-v3.5
  candidates: 20                 # embedding results passed to the reranker (>= top_k)
search:
  top_k: 5                       # results scored per query
  threshold: null                # minimum similarity, or null for none
  canada_filter: true            # drop non-Canadian tools if any Canadian one is returned
```

## Generation config

```yaml
name: e_generation
description: ...
kind: generation
dataset: {version: ..., cases: ..., catalogue: ...}
retrieval: a_engine_parity       # retrieval config behind the agent's search tool
generators:
  - {provider: anthropic, model: claude-haiku-5-5}
  - {provider: cohere, model: command-a-03-2025}
runs: 3                          # runs per generator
prompt_files: []                 # system prompt and tool definition files
```

## Prices

`prices.yaml` holds list prices per model and billed unit, with the source and the date
checked. It is copied whole into every run manifest. Cost is computed from each call's
billed units, so a price change never needs a rerun. A `null` price means the provider does
not publish one.

## Run manifest

Each run creates `runs/<UTC time>_<experiment>/manifest.json` (gitignored) before any API
call. It records the config file and its hash, the model IDs, a prompt hash, the dataset
version and file hashes, the git SHA (and whether the tree had uncommitted changes), the
date, the full price table, and the Python and package versions.
