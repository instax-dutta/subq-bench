# Contributing to subq-bench

Thanks for improving the benchmark. You keep changes testable offline and spend nothing to verify them.

## Set up your environment

Clone the repository and install every optional extra:

```bash
git clone https://github.com/instax-dutta/subq-bench.git
cd subq-bench
uv sync --all-extras
```

Copy `.env.example` to `.env` and add your own `SUBQ_API_KEY` only when you plan to run a live suite. Never commit `.env`.

## Run the offline tests

Run the full test suite and the cost planner before you open a pull request:

```bash
uv run pytest -v
uv run subq-bench plan
uv run subq-bench run-all --profile cheap --dry-run
uv run subq-bench run-all --profile full --dry-run
```

All tests in `tests/` run offline with mocked transports. Your tests must not call `api.subq.ai` and must not require an API key.

## Add or change a suite

1. Put deterministic prompt builders and graders in `src/subq_bench/suites/` and export an `estimate_*_cost(...)` helper
2. Add offline tests for every new task, grader change, and parser change
3. Update the cost rows in `src/subq_bench/cli.py` and the matching table in `README.md`
4. Update the nearest `AGENTS.md` file when you change a contract, a workflow, or ownership

## Stay inside a budget on live runs

Preview every live run first and pass a hard cap:

```bash
uv run subq-bench run-all --profile full --dry-run
uv run subq-bench run-all --profile full --max-budget-usd 8.00
```

The harness checks the budget before each call and writes every charge to `results/ledger.jsonl`.

## Open a pull request

Describe the claim or bug you addressed, list the commands you ran, and paste the test output. Link the issue when one exists.
