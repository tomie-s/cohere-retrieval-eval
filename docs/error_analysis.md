# Error analysis: where the retrieval variants disagree

Which requests each variant wins or loses, and why. The set is small: 37 scored cases, so one
case is about 2.7 percentage points.

| Variant | Setup | hit@1 | hit@3 | hit@5 | MRR |
| --- | --- | --- | --- | --- | --- |
| A | Voyage voyage-3-lite | 19 of 37 | 31 of 37 | 33 of 37 | 0.661 |
| B | Cohere embed-v4.0 | 23 of 37 | 32 of 37 | 33 of 37 | 0.740 |
| C | Voyage, top 20 reranked by Cohere rerank-v3.5 | 24 of 37 | 32 of 37 | 32 of 37 | 0.752 |
| D | Cohere embed-v4.0, top 20 reranked by rerank-v3.5 | 20 of 37 | 31 of 37 | 31 of 37 | 0.680 |

All numbers come from the runs `20261222T204308Z_*` on commit `19665ac` (dataset v1, top 5, no
similarity threshold).

## Takeaways

1. **Reranking changed the order more than it changed what was found.** On Voyage it put a
   correct tool first in 5 more cases (24 against 19), with hit@5 about level (32 against 33).
   On Cohere Embed it showed no gain: 9 cases got worse and 4 got better.
2. **The reranker did not respect constraints.** Asked to consolidate debt without a new loan,
   it returned only loans and lines of credit. Asked for a card with bad credit, it returned
   mostly premium cards. A constraint like this needs handling outside retrieval, for example
   by the agent or a filter.
3. **Cohere Embed's clearest advantage is French.** It ranks a correct tool first in 5 of 7
   French cases, against 1 of 7 for Voyage. In English they tie at 18 of 30.
4. **Label uncertainty is as large as the gaps between variants.** Three labels look too narrow.
   Accepting one more tool in each would put hit@5 at A 33, B 35, C 33 and D 33.
5. **One request fails everywhere.** No variant finds a correct tool for planning student and car
   loan repayments (`debt-04`), and two of its three correct tools never reach the top 20.

## Rank of the first correct tool

`miss` means no correct tool in the results. Ranks differ on 26 of the 37 cases. In 17 of
those, every variant still finds a correct tool in its top 5 and only the order changes. The
other 9 have at least one miss, and so does `debt-04`, which every variant misses.

| Case | Scenario | Language | A | B | C | D |
| --- | --- | --- | --- | --- | --- | --- |
| inv-01 | clear | en | 3 | 1 | 1 | 1 |
| inv-02 | clear | en | 1 | miss | 1 | 1 |
| inv-03 | clear | en | 1 | 1 | 1 | 1 |
| inv-04 | clear | en | 2 | 3 | 1 | 1 |
| inv-05 | clear | en | 1 | 1 | 1 | 1 |
| sav-01 | clear | en | 2 | 1 | 1 | 1 |
| sav-02 | clear | en | miss | 1 | 1 | 2 |
| sav-03 | clear | en | 4 | miss | miss | miss |
| sav-04 | clear | en | 1 | 1 | 1 | 2 |
| debt-01 | clear | en | 1 | 1 | 1 | 1 |
| debt-02 | clear | en | 1 | 1 | 1 | 1 |
| debt-03 | clear | en | 1 | 1 | 1 | 1 |
| debt-04 | clear | en | miss | miss | miss | miss |
| debt-05 | clear | en | 2 | 1 | 1 | 1 |
| bud-01 | clear | en | 1 | 2 | 2 | 2 |
| bud-02 | clear | en | 1 | 1 | 1 | 1 |
| bud-03 | clear | en | 1 | 1 | 1 | 1 |
| bud-04 | clear | en | 1 | 1 | 1 | 2 |
| cred-01 | clear | en | 3 | 2 | 2 | 2 |
| mix-01 | multi-match | en | 2 | 2 | 1 | 3 |
| mix-02 | multi-match | en | 1 | 5 | miss | miss |
| mix-03 | multi-match | en | 1 | 2 | 2 | 2 |
| mix-04 | multi-match | en | 1 | 1 | 1 | 1 |
| mt-01 | clear | en | 1 | 2 | 1 | 1 |
| mt-02 | clear | en | 3 | 1 | 1 | miss |
| edge-04 | clear | en | 1 | 2 | 3 | 3 |
| edge-05 | clear | en | 1 | 1 | 1 | 1 |
| edge-06 | clear | fr | miss | 3 | 1 | 2 |
| conf-01 | conflicting | en | 1 | 1 | 1 | 1 |
| conf-02 | conflicting | en | 3 | 1 | miss | miss |
| conf-03 | conflicting | en | 5 | miss | miss | miss |
| fr-01 | clear | fr | 3 | 1 | 2 | 1 |
| fr-02 | clear | fr | 2 | 1 | 1 | 1 |
| fr-03 | clear | fr | 2 | 1 | 2 | 2 |
| fr-04 | clear | fr | 1 | 1 | 2 | 1 |
| fr-05 | clear | fr | miss | 2 | 2 | 2 |
| fr-06 | clear | fr | 3 | 1 | 1 | 1 |

Regenerate with `python scripts/rank_table.py a_baseline b_cohere_embed c_voyage_rerank d_cohere_stack`.

## Why cases were missed

The four variants have 19 misses across 10 cases. Each miss has one main cause, assigned by
reading the request, the returned tools and their catalogue text. This is one reader's
judgement, so each has a confidence level.

| Cause | Misses | Case (variants) | Evidence | Confidence |
| --- | --- | --- | --- | --- |
| Vocabulary mismatch | 7 | `sav-02` (A) | "Down payment on a house" returns mortgages, not savings accounts. | High |
| | | `debt-04` (A, B, C, D) | "Student loan and a car loan" pulls A to lenders and the others mostly to comparison and planning tools. | Medium |
| | | `fr-05` (A) | French request. Returns lenders; the same request in English (`cred-01`) finds a correct tool at rank 3. | High |
| | | `edge-06` (A) | French request about retirement. Returns insurers and brokerages, all with similar scores. | Medium |
| Constraint ignored | 5 | `conf-02` (C, D) | "I don't want to take out a new loan" returns only loans and lines of credit. | High |
| | | `conf-03` (B, C, D) | "My credit is bad" returns mostly premium rewards cards. | High |
| Label may be too narrow | 3 | `sav-03` (B, C, D) | A plausible answer is returned but not in the label (see below). | Medium |
| Two needs in one request | 2 | `mix-02` (C, D) | For credit card debt plus investing, the reranker prefers tools that touch both topics over a debt specialist. | Low |
| Near-duplicate tools | 1 | `inv-02` (B) | Returns other brokerages; the correct ones are at embedding ranks 6 and 7. | Medium |
| Ambiguous query | 1 | `mt-02` (D) | "Investing. I have about $500." The best rerank score among the returned tools is only 0.46. | Medium |

**The Canada-only filter** is not the main cause of any miss, but it contributes. It runs after
the top 5 is cut, as in the engine, and dropped tools are not replaced: C lost at least one tool
this way in 13 of 37 cases, and so did D. Filtering before the cut would give A a correct tool at
rank 5 for `fr-05` and would change no ranks for B. For C and D the saved scores cannot settle it.

**Smaller moves.** In the 17 cases where only the order changes, one pattern repeats: Untangle Money, a general
planning tool, is ranked above the correct tools for freelancer taxes (`mix-03`, in B, C and D)
and for retirement planning at 55 (`edge-04`, in C and D).

## Labels that may be too narrow

These are noted, not changed. A label fix needs a new dataset version and a rerun of every
variant (see `docs/methodology.md`).

| Case | Tool not in the label | Why it may be correct | Effect if accepted |
| --- | --- | --- | --- |
| `sav-03` | Moka | Sets money aside automatically, though it invests it, so it is not strictly a savings account. | B, C and D no longer miss |
| `inv-02` | TD Easy Trade | No account fees, 100 commission-free trades a year, ETFs and TFSA. | B no longer misses |
| `mt-02` | Questrade | Wealthsimple Trade, a similar self-directed app, is already accepted. | D no longer misses |

Only cases with a miss were checked, with the results in view. That favours variants that
missed more, so the adjusted hit@5 figures above show sensitivity and are not a corrected result.

## Three examples

**Reranking helps: `sav-02`, "I'm saving for a down payment on a house in the next three years."**
Voyage returns five mortgage products and misses. Its top 20 does contain a savings account, Motive
Financial Savvy Savings Account, at rank 18, and the reranker moves it to first.

| A | B | C | D |
| --- | --- | --- | --- |
| miss | 1 | 1 | 2 |

**Reranking hurts: `conf-02`, "I want to consolidate my credit card debt into one payment, but I
don't want to take out a new loan."** The one correct tool, Credit Counselling Society, offers a
debt management program. Cohere Embed ranks it first and Voyage third. The reranker scores it 0.461,
just below the fifth tool sent back in D (0.462), and well below CIBC Personal Loan (0.546).

| A | B | C | D |
| --- | --- | --- | --- |
| 3 | 1 | miss | miss |

**Language matters: `fr-05`, the French version of `cred-01`** ("I'm new to Canada and have no
credit history. How can I build credit?"). The labels are identical. Voyage finds a correct tool in
English but not in French; the other three variants find one at rank 2 in both.

| Case | A | B | C | D |
| --- | --- | --- | --- | --- |
| `cred-01` (English) | 3 | 2 | 2 | 2 |
| `fr-05` (French) | miss | 2 | 2 | 2 |
