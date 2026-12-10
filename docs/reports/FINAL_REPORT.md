# Benchmarking SubQ Savant (`subq-savant-1.4`) on a $15 free credit

Subquadratic recently launched SubQ Savant (`subq-savant-1.4`), claiming a 4M-token context window, subquadratic sparse attention (SSA), sub-45s time to first token at 4M tokens, 386 output tokens per second, 92.6% on RULER at 4M, and 66.4% on DeepSWE, all at $0.10 per 1M input tokens and $0.50 per 1M output tokens with no long-context premium.

I took the $15 free signup credit and ran an independent suite against `https://api.subq.ai/v1` (plus containerized `datacurve/deep-swe` runs on a Linux Docker host). Total tracked spend came to $8.33 across 1,083 API calls and 142.55M prompt tokens (plus about $0.35 in two unlogged diagnostic probes, leaving roughly $6.30 of the $15 credit).

## Summary of results

| Claim or benchmark | Published target | Measured result | Status |
|---|---|---|---|
| SSA prefill scaling | Subquadratic / linear | Power-law exponent alpha = 0.805 (R^2 = 0.967, 32K to 3.52M) | Pass |
| RULER (128K to 3.52M) | 92.6% at 4M | 28/28 (100.0%, 7/7 per tier) | Pass up to 3.52M |
| SSA stress tests (128K, 1M) | N/A | 8/8 (100.0%) at `high` effort | Pass |
| Official `datacurve/deep-swe` (12 tasks) | 66.4% (`avg@4`) | 7/12 (58.3%) `pass@1`, 97.2% F2P, 100.0% P2P | In range |
| 1M-padded repo SWE + 1M JSON/tools | Single-request SWE | 3/3 (100.0%) at 1.14M tokens; 1M JSON & tools OK | Pass |
| `zai-org/LongBench-v2` (24 items) | 68.0% | 15/24 (62.5%): short 50.0%, medium 62.5%, long 75.0% | In range |
| `ArtificialAnalysis/AA-LCR` (40 items) | 84.5% | 21/40 strict string match; 31/40 (77.5%) factual audit | In range |
| 1M multi-doc synthetic reasoning | N/A | 3/3 (100.0%) in 18.4s to 21.2s | Pass |
| 4M context window (free tier) | 4,000,000 tokens | 3,524,901 OK; >=3,850,000 hits `HTTP 429` TPM limit | Capped near 3.5M on free tier |
| TTFT | <45s at 4M (10.28s at 1M) | 28.18s at 1M, 48.91s at 2M, 65.71s at 3.52M | Slower |
| Output throughput | 386 tok/s | 258.8 tok/s (4K), 247.9 tok/s (burst `low`), 22.5 tok/s (3.52M) | Below claim |
| Prefix caching (409K 6-turn loop) | $0.01/1M cached | 99.97% to 99.99% cache hits ($0.0409 to $0.0041/turn) | Pass |
| Concurrency (1 / 4 / 8 at 40K) | 10 concurrent requests | 1/1, 4/4, and 8/8 OK (0 errors, TTFT 2.11s to 2.38s) | Pass |
| API conformance | OpenAI-compatible | 7/7 checks passed | Pass |

## How the measurements were kept honest

Three measurement traps showed up early in smoke testing and shaped the rest of the harness:

1. Single-point tokenizer checks on short prompts are misleading. A 390-token `cl100k_base` sample returned 483 SubQ `prompt_tokens` (1.2385x) because fixed chat-template overhead dominates tiny inputs. Calibrating the marginal slope across two sizes (479 API tokens at ~400 local vs. 7,898 API tokens at 7,945 local) gave a ratio of 0.9817, which landed multi-million-token prompts within 0.2% to 1.7% of target.
2. Every cold latency, RULER, and stress prompt carries a unique `blake2b` hex tag per line so server-side prefix caching cannot inflate cold speed or accuracy (`cached_tokens == 0` on all cold runs).
3. SubQ Savant streams `choices[0].delta.content` token by token, then flushes `choices[0].delta.reasoning` at the very end of the stream as an opaque `rt1.0...` blob in a single chunk. Whenever a request hits `max_tokens` inside reasoning and emits zero answer tokens, the whole completion arrives in ~2 milliseconds at the end, making naive `completion_tokens / (total_s - ttft_any_s)` jump past 900,000 tok/s. The client guards against single-chunk flushes (<0.05s or <3 chunks) and tracks answer-only streaming TPS alongside total end-to-end TPS.

## Prefill scaling and TTFT

![TTFT and subquadratic scaling vs context length](../../charts/01_ttft_scaling_xy.png)

Cold uncached TTFT measurements from `throughput_scaling.json` (`reasoning_effort="low"`, `max_tokens=2500`):

| Target | Actual `prompt_tokens` | Output (`reason` / `answer`) | `ttft_answer_s` | `total_s` | Answer TPS | End-to-end TPS | Cost |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | 4,134 | 619 (347 / 272) | 4.08s | 5.14s | 258.8 tok/s | 120.5 tok/s | $0.00072 |
| 32,000 | 31,879 | 909 (574 / 335) | 5.25s | 6.54s | 258.5 tok/s | 138.9 tok/s | $0.00364 |
| 128,000 | 128,773 | 592 (275 / 317) | 5.36s | 8.51s | 100.8 tok/s | 69.6 tok/s | $0.01317 |
| 512,000 | 510,670 | 395 (28 / 367) | 10.45s | 22.51s | 30.4 tok/s | 17.5 tok/s | $0.05126 |
| 1,000,000 | 1,013,295 | 736 (442 / 294) | 28.18s | 36.36s | 35.9 tok/s | 20.2 tok/s | $0.10170 |
| 2,000,000 | 2,033,234 | 787 (414 / 373) | 48.91s | 65.66s | 22.3 tok/s | 12.0 tok/s | $0.20372 |
| 3,500,000 | 3,524,901 | 475 (131 / 344) | 65.71s | 80.98s | 22.5 tok/s | 5.9 tok/s | $0.35273 |

Fitting a power law across the five uncached points from 32K to 3.52M yields `TTFT ~ N^0.805` (`R^2 = 0.967`). Making the prompt 110x longer (31,879 to 3,524,901 tokens) increased TTFT by only 12.5x (5.25s to 65.71s). The sublinear scaling behavior holds.

Absolute TTFT missed the marketing targets. A 1.01M-token cold prompt took 28.18s (19.23s to 25.24s across six non-aggregation RULER tasks at 1M) rather than 10.28s, and 2.03M tokens already crossed the 45s mark at 48.91s. Because SubQ Savant always runs internal reasoning before emitting answer tokens, that thinking time sits inside TTFT.

## The 4M limit on the free tier

SubQ's documentation lists `subq-savant-1.4` default limits at 5,000,000 input tokens per minute (TPM) and 5,000,000 concurrent input tokens. In practice, on the $15 signup key, a standalone 3,850,000-token probe after more than four minutes of idle time failed with `HTTP 429 (rate_limit_error): Input tokens per minute limit exceeded for model 'subq-savant-1.4'` and empty rate-limit headers (`{}`). Both boundary probes at 3,960,000 and 4,080,000 tokens also returned `HTTP 429`.

Every request at 3,500,000 target tokens (9 out of 9 runs spanning 3,447,263 to 3,541,263 actual tokens) succeeded when paced inside a 65s / 3.4M-token client window. On the free tier, the usable single-request ceiling sits around 3.5M rather than 4.0M.

## Output speed and reasoning budget behavior

![Output throughput vs context length](../../charts/02_throughput_tps_xy.png)

In dedicated short-context burst runs (`max_tokens=8000`) asking for a 900-word essay on Raft consensus, visible streaming reached 247.9 tok/s at `low` effort (1,038 answer tokens across 389 chunks, 527 reasoning tokens, 8.93s total) and 203.4 tok/s at `high` effort (1,133 answer tokens across 407 chunks, 751 reasoning tokens, 9.77s total). On the 4K scaling run, answer streaming reached 258.8 tok/s. When a glossary prompt pushed the model through 6,000 reasoning tokens before hitting `max_tokens`, total generation speed reached 290.3 tok/s (`low`, 20.67s) and 239.9 tok/s (`high`, 25.02s). At 512K to 3.52M context lengths, answer streaming slowed to 22.3 to 35.9 tok/s. None of the tests reached 386 tok/s.

Because reasoning cannot be turned off and shares `max_tokens` with the final response, tight output limits truncate silently. In the initial smoke runs, `common_words_extraction` (`max_tokens=1200`) spent all 1,200 tokens reasoning and returned an empty string, and `ttl_lru_eviction` (`max_tokens=4000`) spent all 4,000 tokens reasoning and returned empty JSON. Raising `max_tokens` to 4,096 and 8,000 fixed both.

## Long-context accuracy across synthetic and public benchmarks

![Accuracy across context and benchmarks vs claims](../../charts/03_accuracy_vs_claims_xy.png)

On our 7-task RULER suite (`niah_single`, `niah_multikey`, `niah_multivalue`, `niah_multiquery`, `variable_tracking`, `common_words_extraction`, `qa_distractor`) at `reasoning_effort="low"` and `max_tokens=4096`, `subq-savant-1.4` scored 28/28 (100.0%) across 128K, 512K, 1M, and 3.5M tokens, including 100% on the 16K/64K smoke set. At 3.45M to 3.54M tokens, TTFT stayed between 62.89s and 67.77s for six tasks and reached 89.73s on `common_words_extraction` (2,614 reasoning tokens).

To probe sparse-attention edge cases where content-based routing might drop intermediate evidence, I ran four targeted stress tests at 128K and 1M tokens (`reasoning_effort="high"`):

1. Absence detection (finding 3 omitted endpoints out of 20 across 1M tokens): 3/3 true positives, 0 false positives in 17.78s.
2. Dense global counting (counting 420 `ERR_503` lines mixed with 280 `ERR_502` lines scattered uniformly across 996,855 tokens): exact 420 in 53.05s using 7,942 reasoning tokens.
3. Near-duplicate code isolation (finding `compute_fee_v11` with rate `0.082` among 15 versions at 1.01M tokens): exact match in 18.81s.
4. Last-write-wins tracking (25 sequential updates to `CONFIG_ROUTING_TOKEN` at 993K tokens): exact 13th and final values in 16.70s.

Results on two public Hugging Face datasets aligned closely with SubQ's published figures:

1. On a balanced 24-question subset of `zai-org/LongBench-v2` (8 short, 8 medium, 8 long up to 1.20M tokens; `high` effort, `max_tokens=8000`, $0.493 spent), the model scored 15/24 (62.5%) vs. SubQ's published 68.0%. Breakdown by length: short 4/8 (50.0%), medium 5/8 (62.5%, with 1 run hitting 8,000/8,000 reasoning tokens), long 6/8 (75.0%). Easy items scored 8/8 (100.0%), hard items 7/16 (43.8%), and `Code Repository Understanding` scored 2/2 (100.0%) at 670,640 and 1,196,671 tokens.
2. On 40 questions from `ArtificialAnalysis/AA-LCR` grouped by `document_set_id` (71K to 112K tokens per set, $0.146 spent thanks to 68.7% prefix cache hits), strict deterministic string matching scored 21/40 (52.5%, including 1 false positive on Q40 where "August 2024" matched "2024" in "June 2024"). Auditing the 220-character prediction excerpts showed 11 strict misses were formatting differences on exact answers (such as `$5,597,456 thousand` vs. `5597456` or `1H24` vs. `H1 2024`), 5 were truncated or omitted a minor conversational word, and 4 were factual errors. Verified factual accuracy is at least 31/40 (77.5%), consistent with SubQ's LLM-judged 84.5% score.

On 3 synthetic multi-document reasoning tasks at 1M tokens (contract addendum override, superseded-draft EBITDA addition, and audit-claim contradiction detection), the model scored 3/3 (100.0%) in 18.37s to 21.21s.

## Reasoning effort frontier

![Reasoning effort trade-off across low, high, and max](../../charts/05_effort_frontier_xy.png)

Testing `low`, `high`, and `max` effort (`max_tokens=16000`) on three tasks showed where extra reasoning pays off:

| Task | `low` | `high` | `max` |
|---|---|---|---|
| Dense global counting (420 at 248K tok) | 700 (66.7% err, 2,103 r-tok, 12.15s, $0.0259) | 422 (0.5% err, 9,901 r-tok, 41.77s, $0.0298) | 420 (0.0% err, 7,193 r-tok, 32.78s, $0.0284) |
| Temporal override (247K tok) | $85,000 (133 r-tok, 7.50s, $0.0248) | $85,000 (129 r-tok, 8.08s, $0.0232) | $85,000 (181 r-tok, 7.14s, $0.0248) |
| SWE `ttl_lru_eviction` (441 tok) | Pass (3,071 r-tok, 13.15s, $0.00175) | Pass (2,192 r-tok, 17.13s, $0.00129) | Pass (4,929 r-tok, 27.33s, $0.00268) |

`low` works fine for retrieval, policy overrides, and moderate code fixes, while dense global counting fails at `low` and needs `high` or `max`.

## Multi-turn caching, concurrency, and 1M coding features

![409K-token 6-turn agent loop latency and caching cost](../../charts/04_agent_loop_caching_xy.png)

In a 6-turn Q&A loop over a 409,147-token corpus, both `/v1/chat/completions` and stateful `/v1/responses` (`previous_response_id`) scored 6/6, recalling all five earlier facts on turn 6. On Chat Completions, turn 1 cost $0.04093 (14.75s), while turns 2 through 6 hit 99.97% to 99.99% prefix caching (409,088 to 409,216 cached tokens), cutting cost to $0.00411 to $0.00415 per turn and latency to 5.59s to 7.59s. On `/v1/responses`, every stateful turn still reported ~409,200 `prompt_tokens` served from the prefix cache (99.96% to 99.99% cached, $0.00411 to $0.00416 per turn).

Across other production checks:

1. Parallel 40K-token requests succeeded 1/1, 4/4, and 8/8 with zero rate-limit errors (`mean_ttft`: 2.11s at c=1, 2.94s at c=4, 2.38s at c=8).
2. Three local multi-file Python SWE tasks padded with 1.14M tokens of distractor Python code passed 3/3 (100.0%) in 28.85s, 31.54s, and 66.32s.
3. Both strict `json_schema` output and tool calling passed at 1.00M input tokens.
4. All 7 API conformance checks passed, confirming `temperature != 1` returns `HTTP 400`, `/v1/responses` preserves `previous_response_id` state, and `GET /v1/models` exposes `subq-savant-1.4`.

## Official `datacurve/deep-swe` results on Docker

To test real multi-language repositories under Harbor/Pier sandboxes, we ran a 12-task deterministic sample of `datacurve-ai/deep-swe` (`--n-tasks 12 --sample-seed 0`, `--n-concurrent 2`) using `mini-swe-agent` (`model_class=litellm`, `temperature=1.0`, `reasoning_effort=high`, `max_tokens=8000`) on an Ubuntu Docker host. After an initial 1-task smoke run with `step_limit=40` hit `LimitsExceeded` (`0/33` F2P, $0.0426), raising `step_limit` to 120 produced zero infrastructure errors across all 12 tasks in 2h 17m:

| Task | API calls | F2P | P2P | Peak context | Prompt tokens (cached %) | Output (reasoning) | Cost | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `anko-typed-variable-bindings` | 47 | 9/9 | 94/94 | 94,157 | 3,099,289 (96.9%) | 24,855 (14,037) | $0.0522 | Pass |
| `arktype-json-schema-refs-depende` | 115 | 25/25 | 1679/1679 | 171,450 | 12,517,343 (98.6%) | 58,564 (33,300) | $0.1706 | Pass |
| `drizzle-orm-window-function-buil` | 67 | 130/130 | 566/566 | 84,309 | 3,678,053 (97.6%) | 26,994 (14,169) | $0.0582 | Pass |
| `koota-query-predicates` | 78 | 43/43 | 172/172 | 167,475 | 7,021,594 (97.6%) | 53,714 (35,368) | $0.1126 | Pass |
| `obsidian-linter-scoped-ignore-ma` | 44 | 33/33 | 1133/1133 | 97,572 | 2,539,656 (96.1%) | 35,208 (25,845) | $0.0519 | Pass |
| `true-myth-iterable-collection-co` | 44 | 96/96 | 561/561 | 81,372 | 1,950,239 (95.7%) | 29,212 (16,094) | $0.0417 | Pass |
| `vitest-duration-sharding` | 74 | 56/56 | 24/24 | 84,091 | 3,456,871 (97.4%) | 36,889 (19,428) | $0.0610 | Pass |
| `dasel-html-document-format` | 51 | 144/146 | 1012/1012 | 76,853 | 2,341,356 (96.6%) | 41,384 (26,130) | $0.0513 | Fail |
| `fastapi-implicit-head-options` | 64 | 41/43 | 3134/3134 | 109,626 | 4,129,281 (97.3%) | 52,284 (36,601) | $0.0776 | Fail |
| `koota-pair-relation-tracking` | 102 | 37/38 | 172/172 | 207,624 | 11,711,524 (98.2%) | 77,673 (49,160) | $0.1752 | Fail |
| `pebble-durability-wait-apis` | 107 | 56/59 | 44/44 | 126,838 | 8,971,617 (98.5%) | 54,440 (35,460) | $0.1290 | Fail |
| `termenv-preserve-ansi-resets` | 34 | 28/35 | 87/87 | 63,360 | 1,174,080 (94.4%) | 41,678 (31,228) | $0.0385 | Fail |

Binary pass rate was 7/12 (58.3% `pass@1`), with 97.19% average F2P across the 12 suites and 100.0% P2P (8,678/8,678 existing tests passing with zero regressions). Every failed trial came within a few edge-case tests (`144/146`, `41/43`, `37/38`, `56/59`, `28/35`). Prefix caching hit 97.74% across the 62.59M prompt tokens, keeping the entire 12-task run to $1.0196 ($0.085 per task).

## Spend and token accounting

| Suite | API calls | Prompt tokens | Cached tokens | Output (reasoning) | Cost (USD) |
|---|---:|---:|---:|---:|---:|
| `conformance` | 15 | 11,837 | 1,152 | 862 (547) | $0.00151 |
| `coding_swe` | 6 | 3,552 | 1,664 | 16,850 (14,483) | $0.00863 |
| `concurrency` | 13 | 521,123 | 0 | 474 (383) | $0.05235 |
| `agent_loop` | 12 | 4,910,854 | 4,500,608 | 483 (349) | $0.08627 |
| `hf_aalcr` | 40 | 3,454,315 | 2,373,888 | 28,905 (26,620) | $0.14623 |
| `effort_frontier` | 9 | 1,487,229 | 17,280 | 30,963 (29,832) | $0.16265 |
| `long_reasoning` | 6 | 3,431,830 | 0 | 1,131 (874) | $0.34375 |
| `ssa_stress` | 8 | 4,510,981 | 0 | 13,253 (13,080) | $0.45772 |
| `hf_longbench_v2` | 24 | 4,771,997 | 0 | 31,541 (29,836) | $0.49297 |
| `padded_swe` | 5 | 5,418,209 | 256 | 8,532 (7,259) | $0.54606 |
| `throughput` | 22 | 12,781,860 | 99,456 | 24,430 (18,784) | $1.28145 |
| `ruler` | 56 | 36,778,227 | 0 | 18,862 (18,284) | $3.68725 |
| `deepswe-12` (Docker) | 827 | 62,590,903 | 61,177,088 | 532,895 (336,820) | $1.01960 |
| `deepswe-smoke-1` (Docker) | 40 | 1,879,509 | 1,794,304 | 32,206 (22,941) | $0.04260 |
| Combined tracked total | 1,083 | 142,552,426 | 69,965,696 | 741,387 (520,092) | $8.32906 |

No hidden long-context pricing premium appeared: the calculated total plus the ~$0.35 unlogged probes matches the console balance drop (~$8.70 spent out of $15.00). Note that 70.2% of all output tokens across the combined runs (520,092 of 741,387, and 90.9% on the non-DeepSWE suites) were reasoning tokens billed at $0.50/1M.

## Scope limits

DeepSWE ran on a 12-task `pass@1` sample rather than all 113 tasks at `avg@4`. Prompts at or above 3.85M tokens were blocked on the free tier by the `HTTP 429` TPM limit. `LongBench-v2` (24/503, capped at <=1.5M tokens) and `AA-LCR` (40/100) are subsets rather than full-dataset runs with an LLM judge.
