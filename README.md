# subq-bench

Independent benchmark, verification, and charting suite for **SubQ Savant** (`subq-savant-1.4`), built to test Subquadratic's published claims and sparse-attention edge cases within their **$15.00** signup credit.

- **Humanized Report:** [FINAL_REPORT.md](FINAL_REPORT.md)
- **Published Gist (with charts):** https://gist.github.com/instax-dutta/33fd24d898121a51778efa2cb87f4ba6
- **Technical Notes & Raw Audit:** [INVESTIGATIVE_REPORT.md](INVESTIGATIVE_REPORT.md)

## Headline Benchmark Results

Ran across **1,083 API calls** (`142,552,426` prompt tokens, `69,965,696` cached tokens, `741,387` output tokens) totaling **$8.32906** tracked spend (plus `~$0.35` in two standalone probes):

| Claim or benchmark | Published target | Measured result | Status |
|---|---|---|---|
| SSA prefill scaling | Subquadratic / linear | Power-law exponent `alpha = 0.805` (`R^2 = 0.967`, `32K -> 3.52M`) | Pass |
| RULER (`128K` to `3.52M`) | `92.6%` at `4M` | **28/28 (100.0%)** (`7/7` per tier) | Pass (up to `3.52M`) |
| SSA stress suite (`128K`, `1M`) | — | **8/8 (100.0%)** at `high` effort | Pass |
| Official `datacurve/deep-swe` (`n=12`) | `66.4%` (`avg@4`) | **7/12 (58.3%)** `pass@1` (`97.2%` F2P, `100.0%` P2P) | In range |
| `1M`-padded repo SWE + `1M` JSON/tools | Single-request SWE | **3/3 (100.0%)** at `1.14M` tokens; `1M` JSON & tools OK | Pass |
| `zai-org/LongBench-v2` (`n=24`) | `68.0%` | **15/24 (62.5%)** (`short` 50%, `medium` 62.5%, `long` 75%) | In range |
| `ArtificialAnalysis/AA-LCR` (`n=40`) | `84.5%` | `21/40` strict match; **31/40 (77.5%)** factual audit | In range |
| `4M` context window (free tier) | `4,000,000` tokens | `3,524,901` OK; `>=3,850,000` hits `HTTP 429` TPM limit | Capped near `3.5M` |
| Time to first token (TTFT) | `<45s` at `4M` (`10.28s` at `1M`) | `28.18s` at `1M`, `48.91s` at `2M`, `65.71s` at `3.52M` | Slower |
| Output throughput | `386 tok/s` | `258.8 tok/s` (`4K`), `247.9 tok/s` (burst `low`), `22.5 tok/s` (`3.52M`) | Below claim |
| Prefix caching (`409K` 6-turn loop) | `$0.01/1M` cached | **99.97%–99.99%** hit (`$0.0409 -> $0.0041/turn`) | Pass |
| Concurrency (`1 / 4 / 8` at `40K`) | `10` concurrent | **1/1, 4/4, 8/8 OK** (`0` errors) | Pass |
| API conformance | OpenAI-compatible | **7/7 checks passed** | Pass |

## Charts

| Chart | File |
|---|---|
| TTFT & Subquadratic Scaling (`4K -> 3.52M`) | [charts/01_ttft_scaling_xy.png](charts/01_ttft_scaling_xy.png) |
| Output Throughput (`tok/s`) vs. Context Length | [charts/02_throughput_tps_xy.png](charts/02_throughput_tps_xy.png) |
| Accuracy (%) Across Context & Benchmarks vs. Claims | [charts/03_accuracy_vs_claims_xy.png](charts/03_accuracy_vs_claims_xy.png) |
| `409K` 6-Turn Agent Loop (Latency & Caching Cost) | [charts/04_agent_loop_caching_xy.png](charts/04_agent_loop_caching_xy.png) |
| `reasoning_effort` (`low` / `high` / `max`) Trade-off | [charts/05_effort_frontier_xy.png](charts/05_effort_frontier_xy.png) |

## Repository Structure

```text
subq-bench/
├── FINAL_REPORT.md                 # Humanized benchmark report (mirrors published Gist)
├── INVESTIGATIVE_REPORT.md         # Detailed findings, methodology traps & tables
├── AGENTS.md                       # Root DOX contract & hierarchy index
├── pyproject.toml                  # Package config & optional extras (datasets, charts, dev)
├── .env.example                    # Placeholder environment config (no secrets)
├── charts/                         # Standalone PNG & SVG multi-series XY charts
├── results/                        # Archived JSON outputs, ledger.jsonl, and calibration.json
├── src/subq_bench/
│   ├── client.py                   # Async HTTP/SSE client with timing & TPM backoff
│   ├── pricing.py                  # Usage normalization & USD pricing calculator
│   ├── budget.py                   # Pre-flight spend caps & JSONL ledger
│   ├── tokens.py                   # Lazy cl100k_base counter, calibration & salted haystacks
│   ├── cli.py                      # Typer CLI entrypoints
│   ├── report.py                   # Markdown scorecard generator
│   ├── charts.py                   # Matplotlib XY chart generator
│   └── suites/
│       ├── api_conformance.py      # Endpoints, calibration, schemas, tools, temperature=1
│       ├── throughput_scaling.py   # Cold TTFT, power-law fit, burst TPS, caching, 4M boundary
│       ├── ruler.py                # 7-task RULER evaluation up to 3.5M tokens
│       ├── long_reasoning.py       # 1M multi-doc temporal overrides, math & contradictions
│       ├── coding_swe.py           # Self-contained multi-file repo SWE tasks + pytest
│       ├── ssa_stress.py           # Absence, dense counting, duplicate code, overwrites
│       ├── extended_evals.py       # Effort frontier, 409K agent loop, 1M SWE, concurrency
│       └── hf_benchmarks.py        # Hugging Face LongBench-v2 & AA-LCR evaluators
└── tests/                          # Zero-network / zero-spend offline unit tests
```

## Setup & Usage

```bash
uv sync --all-extras
cp .env.example .env
# Add your SUBQ_API_KEY in .env
```

Preview costs safely before running any live API calls:

```bash
# View per-suite cost table
uv run subq-bench plan

# Dry-run core verification profile (~$4.18 estimated)
uv run subq-bench run-all --profile full --dry-run

# Run core verification suites with hard spend cap
uv run subq-bench run-all --profile full --max-budget-usd 8.00

# Run extended suites (SSA stress, effort frontier, agent loop, 1M SWE, concurrency, HF evals)
uv run subq-bench run-extended --max-budget-usd 7.50

# Regenerate report & standalone PNG/SVG charts from results/
uv run subq-bench report
uv run subq-bench charts
```

## Offline Unit Tests

```bash
uv run pytest -v
```

All 14 unit tests in [tests/](tests/) run completely offline using `httpx.MockTransport` and local temporary workspaces.
