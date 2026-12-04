from __future__ import annotations

import json

from subq_bench.report import generate_markdown_report
from subq_bench.suites.coding_swe import (
    build_builtin_swe_tasks,
    parse_file_updates,
    verify_swe_patch,
)
from subq_bench.suites.long_reasoning import build_synthetic_reasoning_tasks, grade_reasoning_answer
from subq_bench.suites.ruler import ALL_RULER_TASKS, build_ruler_case, grade_ruler_answer
from subq_bench.suites.throughput_scaling import ScalingSample, fit_ttft_scaling_exponent


def test_ruler_all_tasks_build_and_grade():
    for task in ALL_RULER_TASKS:
        case = build_ruler_case(task, 4_000, trial=0)
        assert case.expected
        perfect = ", ".join(case.expected)
        assert grade_ruler_answer(case, perfect) == 1.0
        assert grade_ruler_answer(case, "unrelated gibberish output") == 0.0


def test_scaling_exponent_fit():
    linear_samples = [
        ScalingSample(
            target_tokens=n,
            prompt_tokens=n,
            cached_tokens=0,
            completion_tokens=100,
            reasoning_tokens=50,
            answer_tokens=50,
            ttft_any_s=n / 100_000.0,
            ttft_reasoning_s=n / 100_000.0,
            ttft_answer_s=n / 90_000.0,
            total_s=n / 100_000.0 + 0.5,
            tps_completion=200.0,
            tps_answer_only=150.0,
            tps_end_to_end=50.0,
            cost_usd=0.01,
            run_kind="cold",
        )
        for n in (32_000, 128_000, 512_000, 1_000_000, 3_850_000)
    ]
    fit = fit_ttft_scaling_exponent(linear_samples)
    assert fit["fitted"] is True
    assert 0.99 <= fit["exponent_alpha"] <= 1.01


def test_synthetic_reasoning_tasks_and_grading():
    tasks = build_synthetic_reasoning_tasks(context_tokens=4_000)
    assert len(tasks) == 3
    for t in tasks:
        assert grade_reasoning_answer(t, f"The answer is {t.expected_answers[0]}.") is True
        assert grade_reasoning_answer(t, "I do not know") is False


def test_swe_tasks_fail_unpatched_and_pass_patched():
    tasks = build_builtin_swe_tasks()
    assert len(tasks) == 3

    # Verify baseline buggy repos actually fail hidden tests
    for t in tasks:
        passed, _, _ = verify_swe_patch(t, {})
        assert passed is False, f"Expected unpatched {t.task_id} to fail tests"

    # Verify path traversal rejection
    ok, _, msg = verify_swe_patch(tasks[0], {"../escape.py": "print(1)"})
    assert ok is False and "Unsafe path" in msg

    # Verify known fix for task 0 passes
    fix_json = json.dumps(
        {
            "files": {
                "pkg/rates.py": (
                    "from decimal import Decimal, ROUND_HALF_EVEN\n\n"
                    "RATES_TO_USD = {'USD': '1.00', 'EUR': '1.085', 'GBP': '1.265'}\n\n"
                    "def to_usd_cents(amount_str: str, currency: str) -> int:\n"
                    "    cents = (Decimal(amount_str) * Decimal(RATES_TO_USD[currency]) * Decimal('100')).quantize(\n"
                    "        Decimal('1'), rounding=ROUND_HALF_EVEN\n"
                    "    )\n"
                    "    return int(cents)\n"
                ),
                "pkg/ledger.py": (
                    "from dataclasses import dataclass\n"
                    "from pkg.errors import ConflictError, InsufficientFundsError\n"
                    "from pkg.rates import to_usd_cents\n\n"
                    "@dataclass(frozen=True)\n"
                    "class Transaction:\n"
                    "    tx_id: str\n"
                    "    src: str\n"
                    "    dst: str\n"
                    "    amount: str\n"
                    "    currency: str\n"
                    "    usd_cents: int\n\n"
                    "class Ledger:\n"
                    "    def __init__(self) -> None:\n"
                    "        self.balances_cents: dict[str, int] = {}\n"
                    "        self.history: dict[str, Transaction] = {}\n\n"
                    "    def deposit(self, account: str, amount_str: str, currency: str = 'USD') -> None:\n"
                    "        cents = to_usd_cents(amount_str, currency)\n"
                    "        self.balances_cents[account] = self.balances_cents.get(account, 0) + cents\n\n"
                    "    def transfer(self, tx_id: str, src: str, dst: str, amount_str: str, currency: str = 'USD') -> Transaction:\n"
                    "        if tx_id in self.history:\n"
                    "            prev = self.history[tx_id]\n"
                    "            if (prev.src, prev.dst, prev.amount, prev.currency) != (src, dst, amount_str, currency):\n"
                    "                raise ConflictError(tx_id)\n"
                    "            return prev\n"
                    "        cents = to_usd_cents(amount_str, currency)\n"
                    "        if self.balances_cents.get(src, 0) < cents:\n"
                    "            raise InsufficientFundsError(src)\n"
                    "        self.balances_cents[src] -= cents\n"
                    "        self.balances_cents[dst] = self.balances_cents.get(dst, 0) + cents\n"
                    "        tx = Transaction(tx_id, src, dst, amount_str, currency, cents)\n"
                    "        self.history[tx_id] = tx\n"
                    "        return tx\n"
                ),
            }
        }
    )
    updates = parse_file_updates(f"```json\n{fix_json}\n```")
    passed, code, out = verify_swe_patch(tasks[0], updates)
    assert passed is True, f"Expected patched task 0 to pass (exit {code}): {out}"


def test_report_generation(tmp_path):
    (tmp_path / "ledger.jsonl").write_text(
        json.dumps(
            {
                "timestamp": 1.0,
                "suite": "throughput",
                "test_name": "cold_scale_3850000",
                "model": "subq-savant-1.4",
                "endpoint": "/v1/chat/completions",
                "prompt_tokens": 3_850_000,
                "cached_tokens": 0,
                "completion_tokens": 500,
                "reasoning_tokens": 200,
                "cost_usd": 0.38525,
                "ttft_any_s": 31.2,
                "ttft_answer_s": 32.0,
                "total_s": 33.0,
                "tps_completion": 380.0,
                "status": "ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    md = generate_markdown_report(tmp_path)
    assert "$0.3852" in md or "$0.3853" in md
    assert (tmp_path / "report.md").exists()
