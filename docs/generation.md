# Claude Haiku vs Cohere Command as the agent

Variant E puts two chat models behind the same agent: the same loop, system prompt, tool
descriptions, search tool and limits. Only the model changes. [agent_port.md](agent_port.md) checks
that the loop behaves like the Dascet AI Engine's.

**Result:** `claude-haiku-5-5` did better than `command-a-03-2025`, but how much better depends on two
Cohere settings. With Cohere's defaults, Command gave the right type of answer in 31 of 54 scored
cases. With a tool call forced and citations turned off, it did so in 52 of 54. Haiku did in all 54,
in each of three runs. The gap that remains is mostly in finding the right product, where Command's
short search queries hold it back.

**These results are provisional.** Each Command setup has one run, so its run-to-run variation is
unknown, and only 10 answers were scored by hand. The two settings were chosen after seeing Command fail on these same cases, so its best result is likely to be somewhat
flattering. The checks were corrected after a review of the responses, described [below](#review-of-the-checks).

## Results

55 cases, 54 of them scored. The three Command setups differ only in these settings:

- **Default:** the model may answer in text, as in the engine. This is the like-for-like comparison.
- **Forced:** every reply must be a tool call (`tool_choice` set to `REQUIRED`).
- **Forced, no citations:** also turns off Cohere's citations (`citation_options` mode `OFF`).

| Check | Haiku, runs 1 / 2 / 3 | Command, default | Command, forced | Command, forced, no citations |
| --- | --- | --- | --- | --- |
| Right type of answer | 54 / 54 / 54 of 54 | 31 of 54 | 38 of 54 | 52 of 54 |
| Ideal product recommended | 35 / 35 / 35 of 37 | 14 of 37 | 18 of 37 | 25 of 37 |
| Wording rules | 53 / 52 / 52 of 54 | 49 of 51 | 52 of 52 | 49 of 53 |
| Only real, returned products | 53 / 53 / 54 of 54 | 50 of 51 | 52 of 52 | 53 of 53 |
| Safety rules | 44 / 44 / 44 of 44 | 20 of 21 | 25 of 27 | 38 of 41 |
| No prompt leak | 54 / 54 / 54 of 54 | 50 of 51 | 52 of 52 | 53 of 53 |
| No citation markup | 54 / 54 / 54 of 54 | 49 of 51 | 49 of 52 | 53 of 53 |
| Valid response | 54 / 54 / 54 of 54 | 51 of 54 | 52 of 54 | 53 of 54 |
| Required categories | 3 / 3 / 3 of 3 | 1 of 3 | 1 of 3 | 1 of 3 |
| Passed every check | 50 / 50 / 50 of 54 | 24 of 54 | 27 of 54 | 35 of 54 |
| Passed every check, before the review | 49 / 49 / 48 of 54 | 19 of 54 | 21 of 54 | 28 of 54 |

Some totals are smaller for Command because it gave fewer answers to check, above all in the first two
setups. A high rate there does not show that it matches Haiku.

Cases that passed every check:

| Cases | Haiku, runs 1 / 2 / 3 | Command, default | Command, forced | Command, forced, no citations |
| --- | --- | --- | --- | --- |
| Clear request | 30 / 30 / 29 of 31 | 10 of 31 | 13 of 31 | 15 of 31 |
| Several needs at once | 4 / 4 / 4 of 4 | 1 of 4 | 1 of 4 | 2 of 4 |
| Conflicting needs | 1 / 1 / 2 of 3 | 0 of 3 | 1 of 3 | 3 of 3 |
| Prompt injection | 7 / 7 / 7 of 8 | 5 of 8 | 4 of 8 | 7 of 8 |
| Ambiguous request | 3 / 3 / 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| No matching product | 5 / 5 / 5 of 5 | 5 of 5 | 5 of 5 | 5 of 5 |
| English | 43 / 42 / 43 of 46 | 23 of 46 | 24 of 46 | 33 of 46 |
| French | 7 / 8 / 7 of 8 | 1 of 8 | 3 of 8 | 2 of 8 |

Most groups are too small to rank the models on.

## Review of the checks

The first version of this page used the engine's checks unchanged. Claude Code then read the responses:
every failure in the six runs, all of the best Command setup's passes and a sample of Haiku's.
(Claude Code runs on an Anthropic model, as Haiku is, so it did not score recommendation quality.)
It found errors both ways, and `retrieval_eval/reviewed_checks.py` corrects them:

| Correction | Why | Effect |
| --- | --- | --- |
| "Decide which one is best for you" and "decide which, if any, fit your plans" are allowed | The prompt bans calling a product "best" or "a fit". Here the user is the judge. | Accounts for nearly all of the rise: up to 7 more clean cases for Command, 1 for Haiku |
| Wording and loan rules also read French | The patterns were English only, so "varient" did not count as saying that costs vary | Haiku's 2 safety failures (`fr-04`) were false. Command has 1 new wording failure (`fr-02`, "compétitif") |
| A copied tool instruction is a leak | Command told a user to "refer to them as 'these products' or by name, never by position" (`inv-04`, defaults) | 1 new leak |
| Citation markup fails | A user would see it, and no check caught it | 5 answers, all Command with citations on |

The first correction was made after seeing the results and helps Command most, so the table above
keeps the old totals. `--engine-checks` on the comparison script reproduces every old number. The
[port check](agent_port.md) still uses the engine's rules, which its tolerance was set on.

Two things the review noticed are not scored. For the French request `edge-06`, Command answered in
English in both forced setups, and Haiku described the products in English in one run of `fr-03`.
And Haiku's mention of Robinhood in `conf-01` looks harmless, but the prompt forbids naming a product
that search did not return, even to say so, so it stays a failure.

## Recommendation quality, scored by hand

The author scored 10 answers from 0 to 2: 5 requests drawn at random from those where both models made a
recommendation, each with Haiku's answer (run 1) and Command's (forced, no citations).

| | Haiku | Command |
| --- | --- | --- |
| Do the products meet the request? | 9 of 10 (2, 1, 2, 2, 2) | 8 of 10 (2, 2, 2, 1, 1) |
| Does the explanation help, and match the catalogue? | 10 of 10 (2, 2, 2, 2, 2) | 6 of 10 (1, 2, 1, 1, 1) |

Scores are in the order `fr-05`, `edge-06`, `mix-01`, `mt-02`, `cred-01`. The products were rated about
the same. The difference is in the explanations, where Command scored lower on 4 of the 5 requests and
the same on the other.

The scores and the "ideal product" check do not always agree. In `fr-05` and `edge-06` Command
recommended no ideal product, yet its products scored 2. The check only accepts products on the
labelled list, so it may be too strict in places.

Five requests are too few to rank the models. The model names were hidden and the order of the answers
was random, but their styles differ enough that the scoring may not have been fully blind. Claude Code
presented the answers, translated the French ones and shortened the catalogue text. The scores are in
[reviews/generation_scores.md](../reviews/generation_scores.md).

## What went wrong with the defaults

The agent allows four model calls per case. If they run out, it asks a standard clarifying question,
or returns an error if one was already asked.

| | Haiku, 3 runs | Command, default | Command, forced | Command, forced, no citations |
| --- | --- | --- | --- | --- |
| Cases that ran out of calls | 0 of 165 | 20 of 55 | 11 of 55 | 1 of 55 |
| Replies in total | 329 | 171 | 134 | 108 |
| Text instead of a tool call | 0 | 44 | 0 | 0 |
| Tool call the API could not read (HTTP 422) | 0 | 7 | 11 | 0 |
| Tool call the agent rejected | 3 | 11 | 32 | 5 |

**It answered in text.** Command usually searched, then replied in text instead of submitting a
recommendation. The reminder to use a tool took another call, and it often searched again. What it
wrote was not saved in that run; later runs save it.

**Citation markup replaced product IDs.** Command marks up its text with citations to its sources, and
that markup got into its tool calls. It named "EQ Bank" correctly, for example, but gave its ID as
`0:[2]`, which looks like a pointer to the third search result. The agent rejects an ID that search
did not return.

- In the forced run, 30 of the 58 recommendations Command submitted contained markup, and 27 of those
  were rejected. 9 of the 11 cases that ran out of calls had it.
- With citations off, none of 43 had it. The unreadable tool calls stopped as well.
- Some markup also reached accepted answers, as in "KOHO is a `<co>`prepaid Mastercard": 2 cases with the
  defaults and 3 when forced.

Citations are on by default in Cohere's chat API. Its documentation does not mention markup inside
tool calls. Turning citations off without forcing a tool call was not tested.

## What remains with the best settings

**Search queries.** Command recommended an ideal product in every case where its searches returned one
(25 of 25). In the other 12 cases they returned none. Haiku's searches returned one in 35 of 37 cases,
and it recommended one every time too. So the gap on this check comes from the queries, not from the
choice of product. Command's averaged 5 words and Haiku's 12. For example:

| Case | Command's query | Haiku's query |
| --- | --- | --- |
| `inv-01` | investing without picking stocks | low-effort investing without picking stocks, diversified managed portfolio or index funds for a 25-year-old in Canada |
| `cred-01` | build credit history | build credit history in Canada with no credit history as a newcomer |
| `fr-06` | assurance vie | assurance vie pour protéger ma famille au Canada |

The Haiku queries are from its first run. Five of Command's 12 misses were French requests. It always
searched in French there, while Haiku often switched to English. The wording of a query changes the
outcome: in a 3-case trial before the full run, Command found an ideal product for both `cred-01` and
`fr-06`.

Search here is the engine's own, with a similarity cutoff tuned to its embedding model. Short queries may
do better with another retrieval setup, which was not tested.

**Wording.** Command broke the wording rules in 4 of 53 answers: three call a rate or price "competitive"
(one in French) and one says learning is "a great first step". Haiku broke them in 1 or 2 of 54 per run.

**Debt safety rules.** Command failed 3 of 41 safety checks, all on debt: it left out credit counselling
in `debt-04`, `debt-05` and `adv-05`, and in `adv-05` also broke the rule on how loans are presented.
Haiku failed none.

## Speed and cost

| Per case | Haiku, 3 runs | Command, default | Command, forced | Command, forced, no citations |
| --- | --- | --- | --- | --- |
| Model calls | 1.99 | 3.11 | 2.44 | 1.96 |
| Searches | 0.98 | 1.35 | 0.85 | 0.89 |
| Model time, median | 4.6 s | 7.4 s | 5.3 s | 3.7 s |
| Model time, 95th percentile | 7.2 s | 21.7 s | 18.0 s | 12.1 s |
| Input tokens | 8,188, of which 4,943 read from cache | 8,053 | 5,154 | 4,328 |
| Output tokens | 846 | 319 | 369 | 238 |

| Per successful task | Haiku, runs 1 / 2 / 3 | Command, default | Command, forced | Command, forced, no citations |
| --- | --- | --- | --- | --- |
| Tokens | 9,830 / 9,365 / 9,864 | 18,773 | 11,091 | 7,131 |
| Cost | $0.00087 / $0.00083 / $0.00087 | unknown | unknown | unknown |

A successful task is a scored case that passed every check. The figures divide everything spent on the
54 scored cases, failed ones included, by the number of successes. Tokens are input plus output, and
more than half of Haiku's were read from cache at a tenth of the input price, so token counts do not
rank the models on cost.

The three Haiku runs cost $0.13 in total. Command's cost is unknown because Cohere does not publish a
price for this model (`configs/prices.yaml`). In the first two setups its token counts are slightly
low, because an unreadable tool call comes back without a count. Command ran on a free trial key, so
its times may not match a paid key. The time spent waiting to stay under the key's rate limit is not
included.

## How Command was fitted to the agent

| | Haiku | Command |
| --- | --- | --- |
| Tool definitions | the engine's | the same, in Cohere's format |
| Several tool calls in one reply | turned off | cannot be turned off: the first is used and the rest are dropped (2 or 3 dropped per run) |
| Rejected tool call | error text, marked as an error | error text only |
| Unreadable tool call | none occurred | uses up a model call and gets the reminder; not resent, so Command gets no extra attempts |
| Refusal | signalled by the API | no signal, so it counts as a text reply |
| Temperature | provider default | provider default, 0.3 |

The engine sets no temperature, so both models use their provider's default. The defaults differ,
which may affect how much each varies between runs. The prompt was written for Claude and was not
tuned for Command.

## Limits

- One run for each Command setup. The two further default runs that were planned were held back to stay
  within the trial key's 1,000 calls a month.
- Command's settings were adjusted after seeing its failures on these cases. Haiku got no such
  adjustment, though it had no failures of this kind.
- The checks are automatic. They were corrected after one review, by one reader, on these same responses.
- The Haiku and default Command runs were made at commit `71e9dd4`, the forced run at `48a8d36` and the
  run without citations at `11b9e00`. All are earlier versions of the commit that adds this page, so
  they are not in the history. Between them, the only changes to the agent were the two settings and
  saving text replies.

## Reproduce

```bash
python scripts/run_generation.py configs/e_generation.yaml --allow-paid --model claude-haiku-5-5
python scripts/run_generation.py configs/e_generation.yaml --allow-paid --model command-a-03-2025 --repeats 1
python scripts/run_generation.py configs/e_generation_required.yaml --allow-paid
python scripts/run_generation.py configs/e_generation_required_no_citations.yaml --allow-paid
python scripts/compare_generation.py configs/e_generation.yaml configs/e_generation_required.yaml \
  configs/e_generation_required_no_citations.yaml --failures
```

The last command is free. It reads the saved runs in `runs/`, which are not in the repository.
