# subq_bench Package

## Purpose

Core runtime, API instrumentation, cost governance, tokenization utilities, CLI entrypoints, and report generation for independently benchmarking SubQ Savant (`subq-savant-1.4`).

## Ownership

- `client.py`: Async `httpx` client (`SubQClient`) for `/v1/models`, `/v1/chat/completions`, and `/v1/responses` with SSE timing, stream-completion checks, and retry handling.
- `pricing.py`: Model pricing table (`SUBQ_PRICING`), `UsageBreakdown` normalization across Chat Completions and Responses payloads, and USD cost calculation.
- `budget.py`: `BudgetTracker` persistent ledger (`results/ledger.jsonl`) and pre-flight `BudgetExceededError` guardrails.
- `tokens.py`: Lazy `tiktoken` (`cl100k_base`) wrapper with offline regex fallback, `TokenCalibration`, and deterministic salted haystack generation (`build_salted_haystack`).
- `cli.py`: `subq-bench` Typer CLI (`plan`, `run-conformance`, `run-throughput`, `run-ruler`, `run-reasoning`, `run-swe`, `run-all`, `run-extended`, `report`, `charts`).
- `report.py`: Claim-vs-measured Markdown scorecard generator (`results/report.md`).
- `charts.py`: Standalone multi-series XY line chart generator (1 chart per PNG/SVG in `charts/`) from `results/*.json`.

## Local Contracts

- **Stream Integrity & TPS Guards**: Streaming requests must verify `data: [DONE]` (Chat Completions) or `response.completed` (Responses API) and raise `IncompleteStreamError` on premature EOF. `tps_completion` and `tps_answer_only` return `None` for single-chunk flushes (`<0.05s` window) so buffered reasoning blobs do not skew tok/s.
- **TPM Rate-Limit Backoff**: `SubQClient` retries `429`/`503`/`529` up to `max_retries=5`, honoring `Retry-After` or scaling `15s..65s` on `429` to clear sliding TPM windows.
- **Reasoning Token Accounting**: Reasoning deltas arrive via `choices[0].delta.reasoning` or `response.reasoning_text.delta`; `completion_tokens` includes `reasoning_tokens` and bills at `$0.50 / 1M`.
- **Budget Safety**: Every live API call must pass `budget.check_can_afford(...)` beforehand and persist actual usage via `budget.record(...)` afterward.
- **Offline Import Safety**: `tokens.py` must never perform network calls at module import time; BPE loading is lazy with an offline regex fallback.

## Work Guidance

- Keep HTTP/SSE parsing transport-agnostic (`httpx.AsyncBaseTransport` injectable on `SubQClient`) so all protocol edge cases stay testable offline.
- Enforce `temperature` omission or `1` on Chat Completions unless specifically testing `400 unsupported_value`.
- Update `cli.py` cost tables and `README.md` whenever suite presets or default model pricing change.

## Verification

- `uv run subq-bench plan`
- `uv run subq-bench run-all --profile cheap --dry-run && uv run subq-bench run-all --profile full --dry-run`

## Child DOX Index

- [suites/AGENTS.md](suites/AGENTS.md) — Independent verification benchmark suites (conformance, throughput/scaling, RULER, long-context reasoning, and single-shot SWE)
