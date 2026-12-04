"""Budget tracking, persistent ledger, and hard spend caps."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from subq_bench.pricing import UsageBreakdown, calculate_cost_usd, estimate_cost_usd


class BudgetExceededError(RuntimeError):
    """Raised before sending a request that would exceed the configured USD cap."""


@dataclass
class LedgerEntry:
    timestamp: float
    suite: str
    test_name: str
    model: str
    endpoint: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cost_usd: float
    ttft_any_s: float | None
    ttft_answer_s: float | None
    total_s: float
    tps_completion: float | None
    status: str


class BudgetTracker:
    """Tracks cumulative spend across runs and enforces hard pre-flight caps."""

    def __init__(self, ledger_path: Path, max_budget_usd: float = 12.0) -> None:
        self.ledger_path = ledger_path
        self.max_budget_usd = max_budget_usd
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._session_spent_usd = 0.0
        self._historical_spent_usd = self._load_historical_spend()

    def _load_historical_spend(self) -> float:
        if not self.ledger_path.exists():
            return 0.0
        total = 0.0
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                total += float(row.get("cost_usd", 0.0))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        return total

    @property
    def session_spent_usd(self) -> float:
        return self._session_spent_usd

    @property
    def total_spent_usd(self) -> float:
        return self._historical_spent_usd + self._session_spent_usd

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.max_budget_usd - self.total_spent_usd)

    def check_can_afford(
        self,
        est_input_tokens: int,
        est_output_tokens: int,
        model: str = "subq-savant-1.4",
        use_total_history: bool = False,
    ) -> float:
        """Raise BudgetExceededError if estimated cost would breach max_budget_usd."""
        est_cost = estimate_cost_usd(est_input_tokens, est_output_tokens, model=model)
        baseline = self.total_spent_usd if use_total_history else self._session_spent_usd
        if baseline + est_cost > self.max_budget_usd:
            raise BudgetExceededError(
                f"Estimated request cost ${est_cost:.4f} plus spent ${baseline:.4f} "
                f"exceeds cap ${self.max_budget_usd:.4f}."
            )
        return est_cost

    def record(
        self,
        *,
        suite: str,
        test_name: str,
        model: str,
        endpoint: str,
        usage: UsageBreakdown,
        ttft_any_s: float | None,
        ttft_answer_s: float | None,
        total_s: float,
        tps_completion: float | None,
        status: str,
    ) -> LedgerEntry:
        cost = calculate_cost_usd(usage, model=model)
        self._session_spent_usd += cost
        entry = LedgerEntry(
            timestamp=time.time(),
            suite=suite,
            test_name=test_name,
            model=model,
            endpoint=endpoint,
            prompt_tokens=usage.prompt_tokens,
            cached_tokens=usage.cached_tokens,
            completion_tokens=usage.completion_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            cost_usd=cost,
            ttft_any_s=ttft_any_s,
            ttft_answer_s=ttft_answer_s,
            total_s=total_s,
            tps_completion=tps_completion,
            status=status,
        )
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(entry)) + "\n")
        return entry
