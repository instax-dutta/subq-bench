"""Suite 4: Multi-Document Long-Context Reasoning (AA-LCR / LongBench-v2 style)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from subq_bench.budget import BudgetTracker
from subq_bench.client import SubQClient
from subq_bench.pricing import estimate_cost_usd
from subq_bench.tokens import TokenCalibration, build_salted_haystack


@dataclass
class ReasoningTask:
    task_id: str
    category: str
    prompt: str
    expected_tokens: int
    expected_answers: list[str]
    grading: str  # "contains_any" | "exact_number" | "all_items"


@dataclass
class ReasoningResult:
    task_id: str
    category: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    passed: bool
    expected: list[str]
    answer_excerpt: str
    ttft_any_s: float | None
    total_s: float
    cost_usd: float


def build_synthetic_reasoning_tasks(
    context_tokens: int = 200_000,
    calibration: TokenCalibration | None = None,
) -> list[ReasoningTask]:
    """Build 3 deterministic multi-document reasoning tasks buried in distractor filings."""
    tasks: list[ReasoningTask] = []

    # Task 1: Temporal Override + Conditional Contract Penalty
    n1 = [
        (
            0.12,
            "DOC-MSA-2024 (Section 8.2): Standard SLA breach penalty for cloud outages is $120,000 per incident.",
        ),
        (
            0.48,
            "DOC-ADDENDUM-2025-Q3 (Clause 3): Amends Section 8.2 of DOC-MSA-2024. Effective Oct 1, 2025, "
            "Tier-1 outages carry a reduced penalty of $85,000 if failover completes under 15 minutes; "
            "otherwise the penalty doubles to $170,000.",
        ),
        (
            0.82,
            "DOC-INCIDENT-402 (Date: Nov 14, 2025): Incident #402 was classified as Tier-1. "
            "Automated failover completed in 11 minutes and 40 seconds.",
        ),
    ]
    h1, l1 = build_salted_haystack(
        context_tokens, seed=101, unique_salt="lcr-t1", needles=n1, calibration=calibration
    )
    tasks.append(
        ReasoningTask(
            task_id="temporal_contract_override",
            category="multi_doc_override",
            prompt=(
                f"{h1}\n\n"
                "Question: Considering all contracts, addendums, and incident logs above, "
                "what exact dollar SLA penalty applies to Incident #402? Reply with the exact dollar amount (e.g., $85,000)."
            ),
            expected_tokens=l1,
            expected_answers=["85,000", "85000"],
            grading="contains_any",
        )
    )

    # Task 2: Cross-Document Arithmetic Filtering Superseded Drafts
    n2 = [
        (0.10, "MEMO-APAC-DRAFT: Q4 adjusted EBITDA for APAC was provisionally estimated at $14.2M (SUPERSEDED)."),
        (0.28, "MEMO-APAC-FINAL: Q4 final audited adjusted EBITDA for APAC is $16.5M."),
        (0.51, "MEMO-EMEA-FINAL: Q4 final audited adjusted EBITDA for EMEA is $22.0M."),
        (0.73, "MEMO-AMER-DRAFT: Q4 adjusted EBITDA for AMER was provisionally estimated at $30.0M (SUPERSEDED)."),
        (0.89, "MEMO-AMER-FINAL: Q4 final audited adjusted EBITDA for AMER is $31.5M."),
    ]
    # 16.5 + 22.0 + 31.5 = 70.0M
    h2, l2 = build_salted_haystack(
        context_tokens, seed=202, unique_salt="lcr-t2", needles=n2, calibration=calibration
    )
    tasks.append(
        ReasoningTask(
            task_id="cross_doc_ebitda_reconciliation",
            category="cross_doc_arithmetic",
            prompt=(
                f"{h2}\n\n"
                "Question: Sum the FINAL audited Q4 adjusted EBITDA across APAC, EMEA, and AMER "
                "(exclude any SUPERSEDED drafts). Reply with the total in millions (e.g., $70.0M)."
            ),
            expected_tokens=l2,
            expected_answers=["70", "70.0"],
            grading="contains_any",
        )
    )

    # Task 3: Contradiction Detection Across Distributed Evidence
    n3 = [
        (0.15, "AUDIT-CLAIM-1: All database backups in Region-North are encrypted with AES-256."),
        (0.30, "AUDIT-CLAIM-2: Zero unauthenticated admin endpoints exist in production."),
        (0.55, "AUDIT-CLAIM-3: Mean API p99 latency stayed below 180ms throughout Q4."),
        (0.72, "EVIDENCE-LOG-A: Region-North backup snapshots verified AES-256-GCM cipher."),
        (0.86, "EVIDENCE-LOG-B: December load test recorded Region-West p99 latency at 340ms for 4 consecutive days in Q4."),
    ]
    h3, l3 = build_salted_haystack(
        context_tokens, seed=303, unique_salt="lcr-t3", needles=n3, calibration=calibration
    )
    tasks.append(
        ReasoningTask(
            task_id="audit_contradiction_detection",
            category="contradiction_detection",
            prompt=(
                f"{h3}\n\n"
                "Question: Which specific AUDIT-CLAIM (1, 2, or 3) is directly contradicted by an EVIDENCE-LOG in the corpus? "
                "Cite the claim ID and the conflicting metric."
            ),
            expected_tokens=l3,
            expected_answers=["AUDIT-CLAIM-3", "CLAIM-3", "CLAIM 3"],
            grading="contains_any",
        )
    )
    return tasks


def grade_reasoning_answer(task: ReasoningTask, answer_text: str) -> bool:
    norm = answer_text.lower()
    if task.grading == "contains_any":
        return any(
            re.search(rf"(?<![a-z0-9]){re.escape(ans.lower())}(?![a-z0-9])", norm)
            for ans in task.expected_answers
        )
    if task.grading == "all_items":
        return all(ans.lower() in norm for ans in task.expected_answers)
    return False


def estimate_reasoning_cost(context_tokens: int = 200_000, num_tasks: int = 3, model: str = "subq-savant-1.4") -> float:
    return estimate_cost_usd(context_tokens * num_tasks, num_tasks * 1_200, model=model)


async def run_long_reasoning_suite(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    context_tokens: int = 200_000,
    reasoning_effort: str = "high",
    calibration: TokenCalibration | None = None,
) -> dict[str, Any]:
    """Run multi-document long-context reasoning tasks."""
    tasks = build_synthetic_reasoning_tasks(context_tokens=context_tokens, calibration=calibration)
    results: list[ReasoningResult] = []
    for t in tasks:
        budget.check_can_afford(t.expected_tokens, 1_500, model=client.model)
        res = await client.chat_completion(
            [{"role": "user", "content": t.prompt}],
            stream=True,
            reasoning_effort=reasoning_effort,
            max_tokens=2_000,
        )
        entry = budget.record(
            suite="long_reasoning",
            test_name=t.task_id,
            model=res.model,
            endpoint=res.endpoint,
            usage=res.usage,
            ttft_any_s=res.timing.ttft_any_s,
            ttft_answer_s=res.timing.ttft_answer_s,
            total_s=res.timing.total_s,
            tps_completion=res.timing.tps_completion(res.usage),
            status="ok",
        )
        passed = grade_reasoning_answer(t, res.answer_text)
        results.append(
            ReasoningResult(
                task_id=t.task_id,
                category=t.category,
                prompt_tokens=res.usage.prompt_tokens,
                completion_tokens=res.usage.completion_tokens,
                reasoning_tokens=res.usage.reasoning_tokens,
                passed=passed,
                expected=t.expected_answers,
                answer_excerpt=res.answer_text[:250],
                ttft_any_s=res.timing.ttft_any_s,
                total_s=res.timing.total_s,
                cost_usd=entry.cost_usd,
            )
        )

    pass_rate = sum(1 for r in results if r.passed) / max(1, len(results))
    summary = {
        "context_tokens_target": context_tokens,
        "reasoning_effort": reasoning_effort,
        "pass_rate": pass_rate,
        "passed": sum(1 for r in results if r.passed),
        "total": len(results),
        "results": [asdict(r) for r in results],
    }
    out_path = results_dir / "long_reasoning.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
