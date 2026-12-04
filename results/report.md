# SubQ Savant Independent Benchmark Report

## Spend & Token Accounting Reconciliation
- **API Requests Logged:** 216
- **Total Prompt Tokens:** 78,082,014 (Cached: 6,994,304)
- **Total Output Tokens:** 176,286 (Reasoning: 160,331)
- **Expected Cost (@ $0.10/1M in, $0.01/1M cached, $0.50/1M out):** **$7.2669**
  *(Compare this total directly against your SubQ Console billing delta to verify the no-long-context-premium claim.)*

## Claim-by-Claim Verification Matrix

| Claim | Target | Measured | Status |
|---|---|---|---|
| 4M Context Window | 4,000,000 tokens | ~3.96M accepted=False (tok=None, recall=None); >4M rejected=False | CHECK |
| TTFT (<45s @ 4M; ~10.3s @ 1M) | <45s @ 4M | 1M=28.18s, ~4M=65.71s (ans=65.71s) | SLOWER (>=45s) |
| Subquadratic Scaling (SSA) | alpha ~ 1.0 | alpha=0.81 (R^2=0.967, sublinear/linear (consistent with SSA)) | PASS |
| Output Throughput | 386 tok/s | peak_answer=258.8 tok/s; burst_e2e=290.3, 239.9 tok/s | BELOW_CLAIM |
| RULER @ 4M | 92.6% | overall=100.0% (128000:100.0%, 512000:100.0%, 1000000:100.0%, 3500000:100.0%) | MEASURED |
| Multi-Doc Long Reasoning | High accuracy | 3/3 (100.0% @ 1,000,000 tok) | MEASURED |
| Single-Shot Repo SWE | 66.4% DeepSWE (agentic) | 3/3 (100.0%) | MEASURED |

## API Conformance Checks

- **[PASS] `models_endpoint`**: Listed models: ['subq-savant-1.4', 'subq-savant-latest', 'subq-snap-1.1', 'subq-snap-1.2', 'subq-snap-latest', 'subq-snap-preview']
- **[PASS] `tokenizer_calibration`**: local=7945, api=7898, ratio=0.9817
- **[PASS] `chat_streaming_reasoning`**: answer_ok=True, reasoning_observed=True, reasoning_tokens=23, chunks=(r:1, a:8)
- **[PASS] `responses_stateful_api`**: response_id=resp_01a23dae255c7879a1ac281bbc4c526f, recalled_secret=True
- **[PASS] `temperature_restriction`**: Rejected as documented: HTTP 400 (invalid_request_error): Unsupported value: 'temperature' must be 1.
- **[PASS] `structured_output_strict`**: parsed={'is_prime': True, 'sum_val': 17}
- **[PASS] `tool_calling_roundtrip`**: tool_calls=1, final_contains_418=True

## Prompt Caching Check
- Cold: 99,485 tokens (cached=0), TTFT=3.210673666995717s, cost=$0.00997
- Warm: 99,484 tokens (cached=99,456, hit=100.0%), TTFT=2.264169625006616s, cost=$0.00101
