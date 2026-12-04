# Offline Test Suite

## Purpose

Zero-credit, offline unit tests verifying SSE stream parsing, token/cost accounting, budget enforcement, benchmark prompt generation, grading logic, SWE patch isolation, and report synthesis.

## Ownership

- `test_client_sse.py`: Mocked `httpx.MockTransport` tests for Chat Completions SSE reasoning/content chunks, premature stream termination (`IncompleteStreamError`), Responses API lifecycle events, and structured `SubQAPIError` parsing.
- `test_pricing_and_budget.py`: Token breakdown parsing across both API formats, USD cost math, persistent `ledger.jsonl` reload, and `BudgetExceededError` pre-flight caps.
- `test_suites_offline.py`: All 7 RULER task generators/graders, power-law scaling regression, multi-doc reasoning grading, unpatched-fail/patched-pass SWE verification + path-traversal rejection, and `report.md` generation.
- `test_extended_offline.py`: SSA stress task builders/graders (`absence_detection`, `dense_global_counting`, `near_duplicate_code`, `last_write_wins`), Hugging Face MC/AA-LCR deterministic graders, and XY chart generation.

## Local Contracts

- **Zero Network / Zero Spend**: All tests in `tests/` must run completely offline using `httpx.MockTransport` or local temp directories—never call `api.subq.ai` or require `SUBQ_API_KEY`.

## Work Guidance

- Add corresponding mocked SSE or deterministic suite tests whenever modifying `client.py`, `pricing.py`, `budget.py`, or any suite's prompt/grader logic.

## Verification

- `uv run pytest -v`

## Child DOX Index

None.
