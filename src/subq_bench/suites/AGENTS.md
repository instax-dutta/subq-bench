# Benchmark Suites

## Purpose

Implements the five independent verification suites that test SubQ Savant's published API, latency, scaling, context-window, retrieval, reasoning, and coding claims within a `$15.00` credit budget.

## Ownership

- `api_conformance.py`: Endpoint checks (`/v1/models`, Chat Completions vs stateful Responses), tokenizer ratio calibration (`calibration.json`), strict `json_schema`, tool calling, and `temperature` restriction check.
- `throughput_scaling.py`: Cold (salted) TTFT & TPS across `4K..3.85M` tokens, power-law scaling fit (`fit_ttft_scaling_exponent`), sustained-output burst TPS (`386 tok/s` claim), `100K` prefix caching probe, and optional `~3.96M` vs `>4.08M` context-boundary test.
- `ruler.py`: Deterministic RULER benchmark across all 4 categories (`niah_single`, `niah_multikey`, `niah_multivalue`, `niah_multiquery`, `variable_tracking`, `common_words_extraction`, `qa_distractor`) up to `3.85M` tokens.
- `long_reasoning.py`: Multi-document temporal contract override, superseded-draft arithmetic reconciliation, and contradiction detection buried in distractor filings.
- `coding_swe.py`: Single-shot multi-file Python repository bugfix tasks verified in isolated temporary workspaces via `pytest`.
- `ssa_stress.py`: Sparse-attention stress tasks (`absence_detection`, `dense_global_counting`, `near_duplicate_code`, `last_write_wins`) across `128K` and `1M` contexts.
- `extended_evals.py`: `reasoning_effort` Pareto frontier (`low`/`high`/`max`), 6-turn `400K` agent loop (`/v1/chat/completions` vs `/v1/responses`), `1M`-padded SWE + `1M` strict JSON/tool checks, and `1/4/8` concurrency sweep.
- `hf_benchmarks.py`: External Hugging Face loaders and deterministic graders for `zai-org/LongBench-v2` and `ArtificialAnalysis/AA-LCR`.

## Local Contracts

- **Sequential Multi-Million Context Execution & TPM Pacing**: `throughput_scaling.py` and `ruler.py` execute `>=1M` requests sequentially and enforce a rolling `65s` / `3.4M`-token client-side pacer; `standard` and `4m_claim` presets target `3.5M` tokens because free-tier accounts reject `>=3.85M` single requests with `HTTP 429` TPM errors.
- **Two-Point Tokenizer Calibration**: `api_conformance.py` calibrates `cl100k_base` vs SubQ `prompt_tokens` using a two-point marginal slope (`400` vs `8,000` tokens) to eliminate chat-template offset.
- **Cost Estimator Parity**: Every suite exports an `estimate_*_cost(...)` helper consumed by `cli.py` for `plan` and `--dry-run` previews.
- **Deterministic Grading & Output**: Each suite grades responses deterministically (no LLM-judge spend) and writes structured JSON results into `results/` (`conformance.json`, `throughput_scaling.json`, `ruler.json`, `long_reasoning.json`, `coding_swe.json`).
- **Patch Isolation (`coding_swe.py`)**: Model-generated file updates must reject path traversal outside the temporary test workspace before running `pytest`.

## Work Guidance

- Always use unique salts per cold latency/RULER run so server-side prefix caching does not skew uncached TTFT or retrieval measurements.
- Keep built-in SWE baseline tasks failing unpatched and passing when fixed; verify both states in offline tests when adding tasks.

## Verification

- `uv run pytest tests/test_suites_offline.py -v`

## Child DOX Index

None.
