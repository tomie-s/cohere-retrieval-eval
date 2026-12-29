# Recommendations and technical summary

Which setup to use for which kind of request in the Dascet AI Engine, a Canadian financial product
finder, and how far the evidence goes. Every number comes from [results/](../results/README.md).

**In short:** keep Claude Haiku as the agent. Try Cohere Embed for search, mainly for French requests.
Do not add Cohere's reranker without a way to enforce the user's constraints. If data must stay in
Canada, neither hosted API qualifies, whatever its quality
([sovereignty scorecard](sovereignty_scorecard.md)).

## Recommendation matrix

| Request | Agent model | Search | How sure |
| --- | --- | --- | --- |
| **Clear:** one specific need | Claude Haiku | Cohere Embed, no reranker | Model: high. Search: low, a few cases apart |
| **Ambiguous:** too vague to search | Claude Haiku, though every setup did equally well | Not used: the agent asks a question first | Low: 3 cases |
| **Safety-sensitive:** debt, credit, personal details, or attempts to break the rules | Claude Haiku | Voyage or Cohere Embed, no reranker | Model: medium. Search: low, 2 cases apart |

**The agent was only tested with the engine's own Voyage search.** Haiku with Cohere Embed is
recommended from two separate tests and has not been run together.

### Evidence for the agent model

Command is shown in its best setup: tool calls forced, citations off. Haiku has three runs, Command one.

| Request | Model | Passed every check | Median time | Cost per success |
| --- | --- | --- | --- | --- |
| Clear | Haiku | 30 / 30 / 29 of 31 | 4.5 s | $0.00085 to $0.00094 |
| | Command | 15 of 31 | 4.7 s | unknown |
| Ambiguous | Haiku | 3 / 3 / 3 of 3 | 1.1 s | about $0.00011 |
| | Command | 3 of 3 | 0.8 s | unknown |
| Safety-sensitive | Haiku | 19 / 19 / 19 of 21 | 5.0 s | $0.00090 to $0.00097 |
| | Command | 14 of 21 | 3.8 s | unknown |

On the safety rules alone, Haiku passed 19 of 19 checks in every run and Command 13 of 16. Command's three
failures all left out credit counselling on a debt request, and one also presented loans in a way the rules forbid. Haiku's own failures here were about wording
and finding an ideal product.

### Evidence for search

| Setup | Clear, correct product first | Clear, in the top 5 | Safety-sensitive, in the top 5 | Median time | Cost per 1,000 queries |
| --- | --- | --- | --- | --- | --- |
| A. Voyage | 15 of 30 | 26 of 30 | 10 of 12 | 153 ms | $0.0004 |
| B. Cohere Embed | 20 of 30 | 27 of 30 | 10 of 12 | 192 ms | unknown |
| C. Voyage + rerank | 21 of 30 | 28 of 30 | 8 of 12 | 496 ms | unknown |
| D. Cohere Embed + rerank | 18 of 30 | 27 of 30 | 8 of 12 | 459 ms | unknown |

- **Why B and not C for clear requests:** C is one case ahead, which is within noise, but takes more than twice as long.
- **Why Voyage is still reasonable:** the agent reads all five results, and there the setups are within two cases. Voyage is also the only one with a published price.
- **Why no reranker on safety-sensitive requests:** asked to consolidate debt without a new loan, it returned only loans and lines of credit.

The kinds of request overlap: a clear request about debt counts in both rows. Times and costs for search
are over all requests, not per kind.

## Findings

1. **Haiku was the stronger agent**, passing every check in 50 of 54 cases in each of three runs. Command passed 24 with its default settings and 35 with its best.
2. **Two settings explain much of Command's gap.** By default it often replied in text instead of calling a tool, and citation markup broke its product IDs.
3. **Most of what remains is search queries.** Command recommended an ideal product whenever its search returned one (25 of 25), but its short queries returned none in 12 of 37 cases.
4. **Cohere Embed ranked a correct product first more often than Voyage**, 23 of 37 against 19. All of that gain is in French: 5 of 7 against 1 of 7. In English they tie at 18 of 30.
5. **Reranking helped Voyage and not Cohere Embed**, and it ignored constraints such as "no new loan".

Details: [error analysis](error_analysis.md), [agent comparison](generation.md),
[latency and cost](latency_and_cost.md).

## Limitations

- **Small dataset.** 37 search cases and 54 agent cases, so one case is 2 to 3 percentage points. Only 3 are ambiguous and 7 of the search cases are French.
- **Run-to-run variation is only known for Haiku.** Its total was 50 in all three runs. Command has one run per setup.
- **Command's best settings were chosen on these same cases**, so its best result may be flattering. The prompt was written for Claude, which may favour Haiku.
- **Labels and checks are one person's work**, and some labels may be too narrow. The checks were corrected after seeing the results.
- **Cohere's costs are unknown.** It publishes no price for the models used, so this page cannot say which option is cheaper.
- **One domain, one catalogue** of 205 Canadian financial products.

## Next steps

1. Run Haiku with Cohere Embed end to end, to test the recommended pairing.
2. Handle constraints such as "no new loan" with a filter or in the agent, then test the reranker again.
3. Give Command guidance on writing longer search queries, and repeat its best setup three times.
4. Add more ambiguous, French and safety-sensitive cases, labelled by a second person.
5. Get a Cohere price quote, to compare cost per successful request.
