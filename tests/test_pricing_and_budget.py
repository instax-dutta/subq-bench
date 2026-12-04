from __future__ import annotations

import pytest

from subq_bench.budget import BudgetExceededError, BudgetTracker
from subq_bench.pricing import UsageBreakdown, calculate_cost_usd, estimate_cost_usd


def test_usage_parsing_and_cost_math():
    chat_usage = UsageBreakdown.from_api_usage(
        {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 200_000,
            "prompt_tokens_details": {"cached_tokens": 400_000},
            "completion_tokens_details": {"reasoning_tokens": 150_000},
        }
    )
    assert chat_usage.uncached_prompt_tokens == 600_000
    assert chat_usage.answer_tokens == 50_000
    # 0.6M * 0.10 + 0.4M * 0.01 + 0.2M * 0.50 = 0.06 + 0.004 + 0.10 = 0.164
    assert calculate_cost_usd(chat_usage) == pytest.approx(0.164)

    resp_usage = UsageBreakdown.from_api_usage(
        {
            "input_tokens": 500_000,
            "output_tokens": 100_000,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 80_000},
        }
    )
    assert resp_usage.prompt_tokens == 500_000
    assert resp_usage.reasoning_tokens == 80_000
    assert calculate_cost_usd(resp_usage) == pytest.approx(0.10)


def test_budget_tracker_cap_and_persistence(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    bt = BudgetTracker(ledger, max_budget_usd=0.20)
    est = bt.check_can_afford(1_000_000, 100_000)
    assert est == pytest.approx(0.15)

    bt.record(
        suite="test",
        test_name="t1",
        model="subq-savant-1.4",
        endpoint="/v1/chat/completions",
        usage=UsageBreakdown(prompt_tokens=1_000_000, completion_tokens=100_000),
        ttft_any_s=1.2,
        ttft_answer_s=1.5,
        total_s=2.0,
        tps_completion=200.0,
        status="ok",
    )
    assert bt.session_spent_usd == pytest.approx(0.15)

    with pytest.raises(BudgetExceededError):
        bt.check_can_afford(1_000_000, 100_000)

    # Reload from disk
    bt2 = BudgetTracker(ledger, max_budget_usd=0.20)
    assert bt2.total_spent_usd == pytest.approx(0.15)
    assert estimate_cost_usd(4_000_000, 0) == pytest.approx(0.40)
