# Latency and cost per variant

What each retrieval variant costs in time and money per query, next to what it gains. This is a
rough estimate from 42 queries, one machine and one afternoon (2026-12-22).

## Quality against latency and cost

hit@1 and MRR are over the 37 scored cases. Differences of one or two cases are within noise.

| Variant | hit@1 | MRR | Median latency | In one line |
| --- | --- | --- | --- | --- |
| A. Voyage | 19 of 37 | 0.661 | 153 ms | The fastest, with a published price of about $0.0004 per 1,000 queries. |
| B. Cohere Embed | 23 of 37 | 0.740 | 192 ms | 4 more correct first results than A for about 40 ms more, about half of it local search over longer vectors. |
| C. Voyage + rerank | 24 of 37 | 0.752 | 496 ms | 5 more correct first results than A, for about three times the median latency and a second paid call. |
| D. Cohere Embed + rerank | 20 of 37 | 0.680 | 459 ms | Slower than B with no gain in quality. |

Reranking adds about a quarter of a second to a typical query, and one billed search unit.

## Latency per query

Milliseconds: median / 95th percentile / slowest.

| Variant | Embed query | Local search | Rerank | Total |
| --- | --- | --- | --- | --- |
| A | 129 / 309 / 424 | 24 / 28 / 47 | none | 153 / 332 / 447 |
| B | 149 / 210 / 287 | 43 / 51 / 81 | none | 192 / 259 / 338 |
| C | 129 / 309 / 424 | 24 / 28 / 47 | 279 / 16,425 / 26,535 | 496 / 16,573 / 26,690 |
| D | 149 / 210 / 287 | 43 / 51 / 81 | 252 / 528 / 1,257 | 459 / 706 / 1,437 |

**A few rerank calls were very slow.** Across every rerank call made for C and D (252, at 10, 20
and 30 candidates), 6 took more than 5 seconds. Three of them fall in the C run above, which is why
its 95th percentile is so high. The cause is not known. C and D use the same reranker, so this is
not evidence that C is slower than D. An application calling the reranker would need a timeout and
a fallback to the embedding order.

## Cost per 1,000 queries

Prices checked on 2026-12-22 (sources in `configs/prices.yaml`).

| Variant | Model | Billed units | Cost |
| --- | --- | --- | --- |
| A | voyage-3-lite | 20,429 input tokens | $0.00041 |
| B | embed-v4.0 | 22,452 input tokens | unknown |
| C | voyage-3-lite | 20,429 input tokens | $0.00041 |
| | rerank-v3.5 | 1,000 search units | unknown |
| D | embed-v4.0 | 22,452 input tokens | unknown |
| | rerank-v3.5 | 1,000 search units | unknown |

Cohere does not publish a price for embed-v4.0 or rerank-v3.5, so those costs are unknown, not zero.
The calls here used a free trial key. Every query billed one search unit at 10, 20 and 30
candidates, so sending fewer candidates would not have lowered the bill. Embedding the 205 tools
is a one-off cost and is not included.

## How it was measured

- **Embedding:** one request per query, sent one after another without the cache, after one
  unrecorded warm-up request. No request was retried.
- **Rerank:** the duration saved when each result was first fetched, earlier the same day. Totals
  add each query's embedding, search and rerank times, so they are estimates, not end-to-end
  timings.
- **Not counted:** waits for the trial key's limit of 10 reranks a minute, and waits before retries.
- **Local search:** plain Python over 205 tools. The engine uses pgvector, so its search time will
  differ. B and D search 1,536-dimension vectors, A and C 512.
- **Runs:** `20261222T211535Z_a_baseline_query-latency`, `20261222T211545Z_b_cohere_embed_query-latency`
  and the rerank timings in `20261222T204308Z_c_voyage_rerank` and `20261222T204308Z_d_cohere_stack`.
  The two embedding runs were made just before their code was committed, so their manifests are
  marked dirty.

`python scripts/latency_report.py` rebuilds the latency and cost tables from the latest runs.
`scripts/measure_latency.py` repeats the embedding measurement, with 43 paid requests per provider.
