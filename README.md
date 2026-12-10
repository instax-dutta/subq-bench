# subq-bench: independent benchmark of SubQ Savant (`subq-savant-1.4`)

[![CI](https://github.com/instax-dutta/subq-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/instax-dutta/subq-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

`subq-bench` is an independent Python benchmark and verification suite for SubQ Savant (`subq-savant-1.4`). The author ran 1,083 API calls against `https://api.subq.ai/v1` in December 2026, spent $8.32906 in tracked charges on a $15.00 free credit, and measured a subquadratic prefill exponent of 0.805, 28/28 on RULER up to 3.52M tokens, and 7/12 `pass@1` on `datacurve/deep-swe`. You can rerun every suite from the same harness, preview each cost before you spend anything, and audit the archived numbers in `results/`.

## Key facts

| Fact | Value |
|---|---|
| Model under test | SubQ Savant, `subq-savant-1.4`, from Subquadratic |
| Benchmark run | December 2026, on the $15.00 free signup tier |
| API calls | 1,083 calls in total, 216 from the local harness and 867 from DeepSWE containers |
| Prompt tokens | 142,552,426 prompt tokens, 69,965,696 of them cached |
| Output tokens | 741,387 output tokens, 520,092 of them reasoning tokens |
| Tracked spend | $8.32906, plus about $0.35 in two unlogged diagnostic probes |
| Unit prices | $0.10 per 1M uncached input tokens, $0.01 per 1M cached input tokens, $0.50 per 1M output tokens |
| Longest accepted request | 3,524,901 prompt tokens, with requests at 3.85M tokens and above returning `HTTP 429` |
| Full narrative report | [docs/reports/FINAL_REPORT.md](docs/reports/FINAL_REPORT.md) |
| Detailed audit report | [docs/reports/INVESTIGATIVE_REPORT.md](docs/reports/INVESTIGATIVE_REPORT.md) |

## What does subq-bench measure?

`subq-bench` tests the published claims for `subq-savant-1.4` and the production behaviour around those claims. The suites cover subquadratic sparse attention (SSA) prefill scaling, time to first token (TTFT) from 4K to 3.52M tokens, output throughput in tokens per second (`tok/s`), RULER retrieval up to 3.52M tokens, four sparse-attention stress tasks, the `low`, `high`, and `max` reasoning-effort frontier, a 409K-token six-turn agent loop, 1M-token software engineering (SWE) tasks, concurrency at 1, 4, and 8 parallel requests, and two public datasets: `zai-org/LongBench-v2` and `ArtificialAnalysis/AA-LCR`.

## What did the benchmark find?

SubQ Savant (`subq-savant-1.4`) scales prefill sublinearly and retrieves accurately up to 3.52M tokens, and SubQ Savant misses the published TTFT and throughput targets starting at 1M tokens. The table reads claim by claim, with the measured value beside each published target:

| Claim or benchmark | Published target | Measured result | Verdict |
|---|---|---|---|
| SSA prefill scaling | Subquadratic, toward linear | Power-law exponent 0.805, R² = 0.967, from 32K to 3.52M tokens | Pass |
| RULER, 128K to 3.52M tokens | 92.6% at 4M tokens | 28/28 tasks correct, 7/7 at every context tier | Pass up to 3.52M tokens |
| SSA stress suite, 128K and 1M tokens | No published target | 8/8 tasks correct at `high` effort | Pass |
| `datacurve/deep-swe`, 12 tasks | 66.4% at `avg@4` over 113 tasks | 7/12 at `pass@1`, 97.2% mean F2P, 100.0% P2P | In range |
| SWE task padded to 1.14M tokens | Single-request repository fix | 3/3 tasks correct, plus 1M-token JSON schema and tool calls | Pass |
| `zai-org/LongBench-v2`, 24 questions | 68.0% | 15/24 correct, 62.5% overall | In range |
| `ArtificialAnalysis/AA-LCR`, 40 questions | 84.5% | 31/40, 77.5% by factual audit of predictions | In range |
| Context window on the free tier | 4,000,000 tokens | 3,524,901 tokens accepted, 3,850,000 tokens and above rejected with `HTTP 429` | Capped near 3.5M tokens |
| TTFT at 1M and 3.52M tokens | Under 45s at 4M tokens, 10.28s at 1M tokens | 28.18s at 1M tokens, 48.91s at 2M tokens, 65.71s at 3.52M tokens | Slower than claimed |
| Output throughput | 386 `tok/s` | 258.8 `tok/s` answer streaming at 4K tokens, 22.5 `tok/s` at 3.52M tokens | Below claim |
| Prefix caching, 409K-token loop | $0.01 per 1M cached tokens | 99.97% to 99.99% cache hits, $0.0409 falling to $0.0041 per turn | Pass |
| Concurrency, 1, 4, and 8 requests at 40K tokens | 10 concurrent requests | 1/1, 4/4, and 8/8 requests succeed, zero errors | Pass |
| API conformance | OpenAI-compatible endpoints | 7/7 conformance checks pass | Pass |

![TTFT and subquadratic scaling against context length, 4K to 3.52M tokens](charts/01_ttft_scaling_xy.png)

The chart above plots cold TTFT against prompt length. Making the prompt 110 times longer, from 31,879 to 3,524,901 tokens, raised TTFT from 5.25s to 65.71s, a 12.5 times increase that fits `TTFT ~ N^0.805` with R² = 0.967.

![Accuracy across context lengths and benchmarks, measured values against published claims](charts/03_accuracy_vs_claims_xy.png)

The chart above compares measured accuracy with each published target. RULER and the SSA stress suite sit at 100.0%, and LongBench-v2, AA-LCR, and DeepSWE fall inside the range that the small sample sizes predict.

## Frequently asked questions

### Does SubQ Savant reach a 4M token context window?

SubQ Savant (`subq-savant-1.4`) accepts a single request of 3,524,901 prompt tokens on the $15.00 free tier and rejects requests at 3,850,000 tokens and above with `HTTP 429`. The rejection message reports an input tokens-per-minute limit, and the rate-limit headers return empty. Every request at a 3.5M token target succeeded across 9 recorded runs, so the usable ceiling on the free tier sits near 3.5M tokens rather than 4.0M tokens.

### Is SubQ Savant prefill scaling subquadratic?

SubQ Savant (`subq-savant-1.4`) shows subquadratic prefill scaling in cold, uncached measurements. TTFT grows as `N^0.805` across prompts from 31,879 to 3,524,901 tokens, with R² = 0.967. A prompt 110 times longer produced a TTFT 12.5 times longer, from 5.25s to 65.71s. Absolute TTFT still misses the published targets, because internal reasoning tokens stream before the first answer token.

### How long does SubQ Savant take to first token at 1M tokens?

SubQ Savant (`subq-savant-1.4`) returns a first answer token after 28.18s for a cold prompt of 1,013,295 tokens. Six RULER tasks at 1M tokens returned first answer tokens between 19.23s and 25.24s. The published figure for 1M tokens is 10.28s, and a 2M-token prompt already crosses the published 45s ceiling at 48.91s.

### How fast does SubQ Savant generate output tokens?

SubQ Savant (`subq-savant-1.4`) streams answer tokens at 258.8 `tok/s` on a 4K-token prompt and at 247.9 `tok/s` in a dedicated short-context burst at `low` effort. Answer streaming falls to 22.3 to 35.9 `tok/s` at context lengths from 512K to 3.52M tokens. None of the measured runs reached the published 386 `tok/s`.

### How accurate is SubQ Savant on long-context benchmarks?

SubQ Savant (`subq-savant-1.4`) scored 28/28, 100.0%, on the seven-task RULER suite at 128K, 512K, 1M, and 3.5M tokens. SubQ Savant scored 15/24, 62.5%, on a balanced LongBench-v2 sample against a published 68.0%, and 31/40, 77.5%, on AA-LCR under a factual audit against a published 84.5%. SubQ Savant scored 8/8, 100.0%, on the four-task SSA stress suite at 128K and 1M tokens at `high` effort.

### How accurate is SubQ Savant on software engineering tasks?

SubQ Savant (`subq-savant-1.4`) passed 7 of 12 tasks, 58.3% at `pass@1`, on a deterministic sample of `datacurve/deep-swe` against a published 66.4% at `avg@4`. Failed trials still reached 97.2% mean F2P and kept 100.0% P2P across 8,678 existing tests. SubQ Savant also passed 3/3 local SWE tasks padded to 1.14M tokens in a single request.

### What does a full subq-bench run cost?

A full `subq-bench` run costs $8.32906 in tracked spend for 1,083 API calls and 142,552,426 prompt tokens. The core profile previews at about $4.18, and the CLI refuses calls above the cap you pass with `--max-budget-usd`. The prices behind the totals are $0.10 per 1M uncached input tokens, $0.01 per 1M cached input tokens, and $0.50 per 1M output tokens, with no long-context premium in the measured charges.

## How did the harness avoid measurement traps?

Three measurement traps shaped the harness, and each trap would distort a naive benchmark:

1. **Tokenizer slope**: A single-point check on a 390-token sample returned 483 API tokens, a ratio of 1.2385, because chat-template overhead dominates short prompts. A two-point calibration, 479 API tokens at about 400 local tokens against 7,898 API tokens at 7,945 local tokens, gives a ratio of 0.9817 and lands multi-million-token targets within 0.2% to 1.7% of the intended size.
2. **Prefix-cache contamination**: Every cold latency, RULER, and stress prompt embeds a unique `blake2b` tag on every line. The tag forces `cached_tokens` to zero on cold runs, so caching cannot inflate cold speed or cold accuracy.
3. **Buffered reasoning flushes**: SubQ Savant streams answer tokens and then flushes the reasoning blob in one final chunk. A request that spends its whole `max_tokens` budget on reasoning returns zero answer tokens in about 2 milliseconds, and a naive throughput formula reports over 900,000 `tok/s`. The client discards single-chunk flushes under 0.05s or under 3 chunks and reports answer-only and end-to-end throughput side by side.

## How do you reproduce the results?

Install the package, then copy the example environment file and add your own key:

```bash
uv sync --all-extras
cp .env.example .env
```

Preview the cost of every suite. The `plan` command and every `--dry-run` flag make zero API calls:

```bash
uv run subq-bench plan
uv run subq-bench run-all --profile full --dry-run
```

Run the core suites under a hard spend cap, then run the extended suites under a second cap:

```bash
uv run subq-bench run-all --profile full --max-budget-usd 8.00
uv run subq-bench run-extended --max-budget-usd 7.50
```

Regenerate the scorecard and the charts from the archived results in `results/`:

```bash
uv run subq-bench report
uv run subq-bench charts
```

Run the offline test suite. The tests use mocked transports and temporary workspaces, so the suite spends no credit and needs no API key:

```bash
uv run pytest -v
```

## What does the repository contain?

```text
subq-bench/
├── README.md                         # This page: findings, FAQ, and reproduction steps
├── CHANGELOG.md                      # Release history
├── CITATION.cff                      # Structured citation metadata for GitHub
├── llms.txt                          # Machine-readable map of the key documents
├── CONTRIBUTING.md                   # Setup, testing, and budget rules for contributors
├── LICENSE                           # MIT licence for code and documents
├── pyproject.toml                    # Package metadata, keywords, and optional extras
├── .env.example                      # Placeholder environment config, no secrets
├── .github/
│   ├── workflows/ci.yml              # Offline test matrix on Python 3.11 to 3.13
│   ├── ISSUE_TEMPLATE/bug_report.md  # Bug report form
│   └── PULL_REQUEST_TEMPLATE.md      # Pull request checklist
├── docs/
│   ├── AGENTS.md                     # Document ownership contract
│   └── reports/
│       ├── FINAL_REPORT.md           # Narrative report with charts and spend table
│       └── INVESTIGATIVE_REPORT.md   # Detailed audit, traps, and per-suite tables
├── charts/                           # Five PNG and SVG charts generated from results/
├── results/                          # Archived JSON runs, calibration.json, and ledger.jsonl
├── src/subq_bench/
│   ├── client.py                     # Async HTTP and SSE client with timing and backoff
│   ├── pricing.py                    # Usage normalisation and USD pricing
│   ├── budget.py                     # Pre-flight spend caps and the JSONL ledger
│   ├── tokens.py                     # Token counter, calibration, and salted haystacks
│   ├── cli.py                        # Typer command line entry points
│   ├── report.py                     # Markdown scorecard generator
│   ├── charts.py                     # Matplotlib chart generator
│   └── suites/
│       ├── api_conformance.py        # Endpoints, calibration, schemas, and tools
│       ├── throughput_scaling.py     # Cold TTFT, power-law fit, burst, caching, boundary
│       ├── ruler.py                  # Seven-task RULER evaluation up to 3.5M tokens
│       ├── long_reasoning.py         # 1M-token multi-document reasoning tasks
│       ├── coding_swe.py             # Multi-file SWE tasks verified with pytest
│       ├── ssa_stress.py             # Absence, counting, duplicates, and overwrites
│       ├── extended_evals.py         # Effort frontier, agent loop, 1M SWE, concurrency
│       └── hf_benchmarks.py          # LongBench-v2 and AA-LCR evaluators
└── tests/                            # Offline unit tests with mocked transports
```

## What are the scope limits?

Read the numbers with these limits in view:

- **DeepSWE sample**: The DeepSWE result covers 12 of 113 tasks at `pass@1` with seed 0, not the full 113 tasks at `avg@4`
- **Context ceiling**: Prompts at 3.85M tokens and above return `HTTP 429` on the free tier, so the suite measures up to 3.52M tokens
- **Dataset subsets**: LongBench-v2 covers 24 of 503 questions capped at 1.5M tokens, and AA-LCR covers 40 of 100 questions with a deterministic grader plus a manual factual audit
- **Reasoning budget**: Reasoning tokens share `max_tokens` with the answer, so analytical and coding prompts need `max_tokens` of 8000 or higher to avoid an empty answer

## How do you cite subq-bench?

Cite the program with the BibTeX entry below, or use the **Cite this repository** button that GitHub builds from `CITATION.cff`:

```bibtex
@software{subq_bench,
  author       = {instax-dutta},
  title        = {{subq-bench}: independent benchmark of SubQ Savant (subq-savant-1.4)},
  year         = {2026},
  url          = {https://github.com/instax-dutta/subq-bench},
  license      = {MIT}
}
```

The published gist with charts sits at https://gist.github.com/instax-dutta/33fd24d898121a51778efa2cb87f4ba6, and the narrative report in [docs/reports/FINAL_REPORT.md](docs/reports/FINAL_REPORT.md) carries the full tables behind every number on this page.

## Licence

`subq-bench` is released under the MIT licence. See [LICENSE](LICENSE) for the full text.
