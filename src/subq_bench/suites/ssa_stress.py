"""Suite 6: Subquadratic Sparse Attention (SSA) Stress Tests.

Probes architectural failure modes of sparse routing across long contexts:
1. Absence / Negative Detection (which endpoints never appear)
2. Dense Global Counting (uniformly scattered events across the entire context)
3. Near-Duplicate Code Distractors (15 similar functions, 1 subtle bug)
4. Last-Write-Wins Overwrites (25 sequential updates to the same config key)
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from subq_bench.budget import BudgetTracker
from subq_bench.client import SubQClient
from subq_bench.pricing import estimate_cost_usd
from subq_bench.tokens import TokenCalibration, build_salted_haystack


@dataclass
class StressCase:
    task: str
    context_target: int
    prompt: str
    expected: dict[str, Any]
    approx_local_tokens: int


@dataclass
class StressResult:
    task: str
    context_target: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    score: float
    passed: bool
    detail: str
    ttft_any_s: float | None
    total_s: float
    cost_usd: float


def build_ssa_stress_cases(
    context_target: int,
    *,
    calibration: TokenCalibration | None = None,
) -> list[StressCase]:
    """Build all 4 sparse-attention stress tasks at `context_target` tokens."""
    cases: list[StressCase] = []
    rng = random.Random(context_target + 4242)

    # 1. Absence Detection (20 endpoints, 3 strictly omitted)
    all_eps = [f"EP-{i:02d}" for i in range(1, 21)]
    omitted = ["EP-04", "EP-11", "EP-17"]
    present = [e for e in all_eps if e not in omitted]
    needles_1 = [
        (0.05 + 0.90 * (idx / len(present)), f"ROUTER-HEARTBEAT: Endpoint {ep} handled 200 OK traffic.")
        for idx, ep in enumerate(present)
    ]
    h1, l1 = build_salted_haystack(
        context_target, seed=context_target + 1, unique_salt=f"ssa-abs-{context_target}", needles=needles_1, calibration=calibration
    )
    p1 = (
        f"{h1}\n\n"
        f"Audit List: {', '.join(all_eps)}.\n"
        "Question: Which endpoints from the Audit List NEVER appear anywhere in the ROUTER-HEARTBEAT logs above? "
        "Reply ONLY with the missing endpoint IDs separated by commas."
    )
    cases.append(StressCase("absence_detection", context_target, p1, {"omitted": omitted, "present": present}, l1))

    # 2. Dense Global Counting (hundreds of scattered ERR_503 vs ERR_502 lines)
    target_count = 180 if context_target <= 200_000 else 420
    decoy_count = 120 if context_target <= 200_000 else 280
    events = ["STATUS=ERR_503"] * target_count + ["STATUS=ERR_502"] * decoy_count
    rng.shuffle(events)
    needles_2 = [
        (0.02 + 0.96 * (idx / len(events)), f"METRICS-EVENT #{idx+1:04d}: {ev} node=west-{idx % 9}.")
        for idx, ev in enumerate(events)
    ]
    h2, l2 = build_salted_haystack(
        context_target, seed=context_target + 2, unique_salt=f"ssa-cnt-{context_target}", needles=needles_2, calibration=calibration
    )
    p2 = (
        f"{h2}\n\n"
        "Question: Count the EXACT total number of METRICS-EVENT lines above that contain `STATUS=ERR_503` "
        "(do NOT include `STATUS=ERR_502`). Reply with ONLY the integer count."
    )
    cases.append(StressCase("dense_global_counting", context_target, p2, {"count": target_count}, l2))

    # 3. Near-Duplicate Code Distractors (15 nearly-identical functions, 1 wrong constant)
    needles_3 = []
    for v in range(1, 16):
        rate = "0.082" if v == 11 else "0.075"
        fn_code = (
            f"def compute_fee_v{v:02d}(amount_cents: int, tier: int) -> int:\n"
            f"    base = int(round(amount_cents * {rate}))\n"
            f"    return base + (250 if tier >= 2 else 0)"
        )
        needles_3.append((0.04 + 0.92 * ((v - 1) / 14), fn_code))
    h3, l3 = build_salted_haystack(
        context_target, seed=context_target + 3, unique_salt=f"ssa-dup-{context_target}", needles=needles_3, calibration=calibration
    )
    p3 = (
        f"{h3}\n\n"
        "Question: Above are 15 versions (`compute_fee_v01` through `compute_fee_v15`). "
        "Exactly ONE version uses a multiplier different from `0.075`. Which function name is it and what multiplier does it use?"
    )
    cases.append(StressCase("near_duplicate_code", context_target, p3, {"fn": "compute_fee_v11", "rate": "0.082"}, l3))

    # 4. Last-Write-Wins Overwrites (25 sequential updates, ask for 13th and final)
    vals = [f"TOK-{rng.randint(10000, 99999)}" for _ in range(25)]
    needles_4 = [
        (0.03 + 0.94 * (idx / 24), f"CONFIG-UPDATE #{idx+1:02d}: SET CONFIG_ROUTING_TOKEN = {val}.")
        for idx, val in enumerate(vals)
    ]
    h4, l4 = build_salted_haystack(
        context_target, seed=context_target + 4, unique_salt=f"ssa-lww-{context_target}", needles=needles_4, calibration=calibration
    )
    p4 = (
        f"{h4}\n\n"
        "Question: Track all `CONFIG-UPDATE` lines for `CONFIG_ROUTING_TOKEN` in order (#01 to #25). "
        "What is (a) the value set at `#13` and (b) the FINAL value after `#25`? "
        "Format: `#13=<token>, FINAL=<token>`."
    )
    cases.append(StressCase("last_write_wins", context_target, p4, {"val_13": vals[12], "val_25": vals[24]}, l4))
    return cases


def grade_ssa_stress(case: StressCase, answer_text: str) -> tuple[float, bool, str]:
    norm = answer_text.upper()
    if case.task == "absence_detection":
        omitted = case.expected["omitted"]
        present = case.expected["present"]
        tp = sum(1 for ep in omitted if ep in norm)
        fp = sum(1 for ep in present if re.search(rf"\b{ep}\b", norm))
        score = max(0.0, (tp - 0.5 * fp) / len(omitted))
        passed = tp == len(omitted) and fp == 0
        return score, passed, f"tp={tp}/{len(omitted)}, fp={fp}, ans={answer_text[:120]}"

    if case.task == "dense_global_counting":
        target = int(case.expected["count"])
        nums = [int(n.replace(",", "")) for n in re.findall(r"\b\d[\d,]*\b", answer_text)]
        pred = nums[-1] if nums else None
        if pred is None:
            return 0.0, False, f"no integer parsed from {answer_text[:120]}"
        rel_err = abs(pred - target) / max(1, target)
        score = max(0.0, 1.0 - rel_err)
        return score, pred == target, f"pred={pred}, expected={target}, rel_err={rel_err*100:.1f}%"

    if case.task == "near_duplicate_code":
        fn_ok = case.expected["fn"].upper() in norm
        rate_ok = case.expected["rate"] in answer_text
        score = 0.5 * fn_ok + 0.5 * rate_ok
        return score, fn_ok and rate_ok, f"fn_ok={fn_ok}, rate_ok={rate_ok}, ans={answer_text[:120]}"

    if case.task == "last_write_wins":
        v13_ok = case.expected["val_13"].upper() in norm
        v25_ok = case.expected["val_25"].upper() in norm
        score = 0.5 * v13_ok + 0.5 * v25_ok
        return score, v13_ok and v25_ok, f"v13_ok={v13_ok}, v25_ok={v25_ok}, ans={answer_text[:120]}"

    raise ValueError(f"Unknown stress task: {case.task}")


def estimate_ssa_stress_cost(sizes: list[int], model: str = "subq-savant-1.4") -> float:
    return estimate_cost_usd(sum(sizes) * 4, len(sizes) * 4 * 1_500, model=model)


async def run_ssa_stress_suite(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    sizes: list[int] | None = None,
    reasoning_effort: str = "high",
    calibration: TokenCalibration | None = None,
) -> dict[str, Any]:
    """Run all 4 SSA stress tests across target context sizes."""
    run_sizes = sizes or [128_000, 1_000_000]
    results: list[StressResult] = []
    recent_usage: list[tuple[float, int]] = []
    tpm_ceiling = 3_400_000

    for sz in run_sizes:
        cases = build_ssa_stress_cases(sz, calibration=calibration)
        for case in cases:
            while True:
                now = time.monotonic()
                recent_usage[:] = [(ts, tok) for ts, tok in recent_usage if now - ts < 65.0]
                if not recent_usage or sum(tok for _, tok in recent_usage) + sz <= tpm_ceiling:
                    break
                await asyncio.sleep(max(1.0, 65.5 - (now - recent_usage[0][0])))

            budget.check_can_afford(case.approx_local_tokens, 2_000, model=client.model)
            res = await client.chat_completion(
                [{"role": "user", "content": case.prompt}],
                stream=True,
                reasoning_effort=reasoning_effort,
                max_tokens=8_000,
            )
            recent_usage.append((time.monotonic(), res.usage.prompt_tokens or sz))
            entry = budget.record(
                suite="ssa_stress",
                test_name=f"{case.task}_{sz}",
                model=res.model,
                endpoint=res.endpoint,
                usage=res.usage,
                ttft_any_s=res.timing.ttft_any_s,
                ttft_answer_s=res.timing.ttft_answer_s,
                total_s=res.timing.total_s,
                tps_completion=res.timing.tps_completion(res.usage),
                status="ok",
            )
            score, passed, detail = grade_ssa_stress(case, res.answer_text)
            results.append(
                StressResult(
                    task=case.task,
                    context_target=sz,
                    prompt_tokens=res.usage.prompt_tokens,
                    completion_tokens=res.usage.completion_tokens,
                    reasoning_tokens=res.usage.reasoning_tokens,
                    score=score,
                    passed=passed,
                    detail=detail,
                    ttft_any_s=res.timing.ttft_any_s,
                    total_s=res.timing.total_s,
                    cost_usd=entry.cost_usd,
                )
            )

    summary = {
        "sizes": run_sizes,
        "reasoning_effort": reasoning_effort,
        "overall_score": sum(r.score for r in results) / max(1, len(results)),
        "exact_pass_rate": sum(1 for r in results if r.passed) / max(1, len(results)),
        "results": [asdict(r) for r in results],
    }
    out_path = results_dir / "ssa_stress.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
