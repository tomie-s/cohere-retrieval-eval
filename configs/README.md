# Experiment configs

One YAML file per experiment. `retrieval_eval/config.py` loads them and rejects a missing,
misspelled or unknown key before a run starts. A file's `name` must match its file name.

| File | Variant | Embedder | Reranker |
| --- | --- | --- | --- |
| `a_engine_parity.yaml` | A, engine settings | voyage-3-lite | none |
| `a_baseline.yaml` | A | voyage-3-lite | none |
| `b_cohere_embed.yaml` | B | embed-v4.0 | none |
| `c_voyage_rerank.yaml` | C | voyage-3-lite | rerank-v3.5, top 20 |
| `c_voyage_rerank_n10.yaml`, `c_voyage_rerank_n30.yaml` | C, sensitivity to N | voyage-3-lite | rerank-v3.5, top 10 or 30 |
| `d_cohere_stack.yaml` | D | embed-v4.0 | rerank-v3.5, top 20 |
| `d_cohere_stack_n10.yaml`, `d_cohere_stack_n30.yaml` | D, sensitivity to N | embed-v4.0 | rerank-v3.5, top 10 or 30 |
| `e_engine_parity.yaml` | E, check against the engine | claude-haiku-5-5 | |
| `e_generation.yaml` | E | claude-haiku-5-5 vs command-a-03-2025 | |
| `e_generation_required.yaml` | E, sensitivity to tool choice | command-a-03-2025 | |
| `e_generation_required_no_citations.yaml` | E, sensitivity to citations | command-a-03-2025 | |

`a_engine_parity` reproduces the engine's production search (similarity threshold 0.45,
top 5, Canada-only filter) and must match the engine's recorded result before anything else
is compared. Variants A to D are compared without a threshold, because a similarity cutoff
tuned to one embedding model does not transfer to another.

`e_engine_parity` runs the Python agent loop with Haiku on the engine's own 43 cases. It must stay
within the engine's regression tolerance of its saved Haiku runs (`retrieval_eval/parity.py`)
before Command is run.

`e_generation` leaves both models free to answer in text, as the engine does, and is the
like-for-like comparison. `e_generation_required` forces Command to call a tool in every reply. It
was added after the first Command run and only shows how much that setting matters.
`e_generation_required_no_citations` also turns off Cohere's citations, whose markup got into
Command's tool calls in that run.

With a reranker, the top N candidates by embedding go to the reranker with the same query text
(prefix included) and the same tool text that were embedded. It returns the top 5, and the
Canada-only filter runs last, as without a reranker, so reranking is the only difference
between C and A, and between D and B.
N = 20 is the reported result, fixed before any rerank run. N = 10 and 30 only show how
sensitive it is to N; picking the best N on the scored cases would overstate the gain.

## Retrieval config

```yaml
name: c_voyage_rerank            # must match the file name
description: ...
kind: retrieval
dataset:
  version: engine-v1.0           # label from data/README.md
  cases: data/cases.jsonl
  catalogue: data/catalogue.jsonl
query_prefix: "..."              # prepended to every query before embedding and reranking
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
  - {provider: cohere, model: command-a-03-2025}   # optional, cohere only: tool_choice: REQUIRED, citations: "OFF"
runs: 3                          # runs per generator
prompt_files:
  system_prompt: prompts/engine_v1.0/system_prompt.txt
  tool_definitions: prompts/engine_v1.0/tools.json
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
