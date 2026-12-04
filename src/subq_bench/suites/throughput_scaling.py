"""Suite 2: TTFT, Output TPS (386 tok/s claim), SSA Scaling Curve, Caching, and 4M Boundary."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from subq_bench.budget import BudgetTracker
from subq_bench.client import SubQAPIError, SubQClient
from subq_bench.pricing import estimate_cost_usd
from subq_bench.tokens import TokenCalibration, build_salted_haystack

THROUGHPUT_PRESETS: dict[str, list[int]] = {
    "quick": [4_000, 64_000, 256_000, 1_000_000],
    "standard": [4_000, 32_000, 128_000, 512_000, 1_000_000, 2_000_000, 3_500_000],
    "4m_focus": [1_000_000, 3_500_000],
}


@dataclass
class ScalingSample:
    target_tokens: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    answer_tokens: int
    ttft_any_s: float | None
    ttft_reasoning_s: float | None
    ttft_answer_s: float | None
    total_s: float
    tps_completion: float | None
    tps_answer_only: float | None
    tps_end_to_end: float | None
    cost_usd: float
    run_kind: str  # cold | cached | burst | boundary


def fit_ttft_scaling_exponent(samples: list[ScalingSample], min_tokens: int = 32_000) -> dict[str, Any]:
    """Fit power law TTFT(N) = c * N^alpha on uncached samples >= min_tokens.

    alpha ~ 1.0 indicates linear prefill scaling; alpha ~ 2.0 indicates quadratic attention.
    """
    pts = [
        (s.prompt_tokens, s.ttft_any_s)
        for s in samples
        if s.run_kind == "cold"
        and s.cached_tokens == 0
        and s.prompt_tokens >= min_tokens
        and s.ttft_any_s is not None
        and s.ttft_any_s > 0
    ]
    if len(pts) < 2:
        return {"fitted": False, "reason": "Need at least 2 uncached samples >= 32K tokens."}

    xs = np.log(np.array([p[0] for p in pts], dtype=float))
    ys = np.log(np.array([p[1] for p in pts], dtype=float))
    alpha, log_c = np.polyfit(xs, ys, 1)
    y_pred = alpha * xs + log_c
    ss_res = float(np.sum((ys - y_pred) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "fitted": True,
        "points": len(pts),
        "exponent_alpha": float(alpha),
        "r_squared": r2,
        "interpretation": (
            "sublinear/linear (consistent with SSA)"
            if alpha <= 1.25
            else ("superlinear" if alpha < 1.75 else "near-quadratic")
        ),
    }


def estimate_throughput_cost(
    context_sizes: list[int],
    *,
    include_burst: bool = True,
    include_caching: bool = True,
    include_boundary: bool = False,
    model: str = "subq-savant-1.4",
) -> float:
    total_in = sum(context_sizes)
    total_out = len(context_sizes) * 700
    if include_burst:
        total_in += 12_000
        total_out += 4_500
    if include_caching:
        total_in += 200_000
        total_out += 600
    if include_boundary:
        total_in += 3_960_000
        total_out += 200
    return estimate_cost_usd(total_in, total_out, model=model)


async def run_throughput_suite(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    preset: str = "standard",
    custom_sizes: list[int] | None = None,
    calibration: TokenCalibration | None = None,
    include_burst: bool = True,
    include_caching: bool = True,
    include_boundary: bool = False,
) -> dict[str, Any]:
    """Run TTFT scaling, TPS burst speed, prompt caching, and optional 4M boundary checks."""
    sizes = custom_sizes or THROUGHPUT_PRESETS[preset]
    samples: list[ScalingSample] = []
    run_id = uuid.uuid4().hex[:6]
    # Track (finish_time, prompt_tokens) over a 65s window to avoid tripping account TPM limits.
    recent_usage: list[tuple[float, int]] = []
    tpm_ceiling = 3_400_000

    async def _pace_tpm(next_tokens: int) -> None:
        while True:
            now = time.monotonic()
            recent_usage[:] = [(ts, tok) for ts, tok in recent_usage if now - ts < 65.0]
            used = sum(tok for _, tok in recent_usage)
            if not recent_usage or used + next_tokens <= tpm_ceiling:
                return
            oldest_ts = recent_usage[0][0]
            wait_s = max(1.0, 65.5 - (now - oldest_ts))
            await asyncio.sleep(wait_s)

    # 1. Cold TTFT & TPS across context sizes (sequential to respect concurrent input limit)
    for ctx in sizes:
        await _pace_tpm(ctx)
        needle = f"RECORD-ID-{ctx}: The regional throughput benchmark anchor code is ZETA-{ctx}."
        haystack, approx_local = build_salted_haystack(
            ctx,
            seed=ctx,
            unique_salt=f"cold-{run_id}-{ctx}",
            needles=[(0.5, needle)],
            calibration=calibration,
        )
        prompt = (
            f"{haystack}\n\n"
            "Task: Find the regional throughput benchmark anchor code in the logs above, "
            "then write a 250-word operational summary referencing 4 distinct log entries."
        )
        budget.check_can_afford(approx_local, 1_000, model=client.model)
        res = await client.chat_completion(
            [{"role": "user", "content": prompt}],
            stream=True,
            reasoning_effort="low",
            max_tokens=2_500,
        )
        recent_usage.append((time.monotonic(), res.usage.prompt_tokens or ctx))
        entry = budget.record(
            suite="throughput",
            test_name=f"cold_scale_{ctx}",
            model=res.model,
            endpoint=res.endpoint,
            usage=res.usage,
            ttft_any_s=res.timing.ttft_any_s,
            ttft_answer_s=res.timing.ttft_answer_s,
            total_s=res.timing.total_s,
            tps_completion=res.timing.tps_completion(res.usage),
            status="ok",
        )
        samples.append(
            ScalingSample(
                target_tokens=ctx,
                prompt_tokens=res.usage.prompt_tokens,
                cached_tokens=res.usage.cached_tokens,
                completion_tokens=res.usage.completion_tokens,
                reasoning_tokens=res.usage.reasoning_tokens,
                answer_tokens=res.usage.answer_tokens,
                ttft_any_s=res.timing.ttft_any_s,
                ttft_reasoning_s=res.timing.ttft_reasoning_s,
                ttft_answer_s=res.timing.ttft_answer_s,
                total_s=res.timing.total_s,
                tps_completion=res.timing.tps_completion(res.usage),
                tps_answer_only=res.timing.tps_answer_only(res.usage),
                tps_end_to_end=res.timing.tps_end_to_end(res.usage),
                cost_usd=entry.cost_usd,
                run_kind="cold",
            )
        )

    # 2. Output TPS Burst Test (verifies 386 tok/s claim with long sustained generation)
    burst_results: list[dict[str, Any]] = []
    if include_burst:
        for effort in ("low", "high"):
            burst_prompt = (
                "Generate a numbered technical glossary of 80 distinct distributed-systems terms. "
                "For each term, write 15-20 words of concise technical definition. Output all 80 items."
            )
            budget.check_can_afford(100, 3_000, model=client.model)
            res = await client.chat_completion(
                [{"role": "user", "content": burst_prompt}],
                stream=True,
                reasoning_effort=effort,
                max_tokens=6_000,
            )
            entry = budget.record(
                suite="throughput",
                test_name=f"tps_burst_{effort}",
                model=res.model,
                endpoint=res.endpoint,
                usage=res.usage,
                ttft_any_s=res.timing.ttft_any_s,
                ttft_answer_s=res.timing.ttft_answer_s,
                total_s=res.timing.total_s,
                tps_completion=res.timing.tps_completion(res.usage),
                status="ok",
            )
            burst_results.append(
                {
                    "reasoning_effort": effort,
                    "completion_tokens": res.usage.completion_tokens,
                    "reasoning_tokens": res.usage.reasoning_tokens,
                    "answer_tokens": res.usage.answer_tokens,
                    "ttft_any_s": res.timing.ttft_any_s,
                    "ttft_answer_s": res.timing.ttft_answer_s,
                    "total_s": res.timing.total_s,
                    "tps_completion": res.timing.tps_completion(res.usage),
                    "tps_answer_only": res.timing.tps_answer_only(res.usage),
                    "tps_end_to_end": res.timing.tps_end_to_end(res.usage),
                    "cost_usd": entry.cost_usd,
                }
            )

    # 3. Prompt Caching Test (100K prefix repeated back-to-back)
    caching_result: dict[str, Any] | None = None
    if include_caching:
        shared_prefix, approx_local = build_salted_haystack(
            100_000,
            seed=777,
            unique_salt=f"cache-test-{run_id}",
            needles=[
                (0.2, "CACHE-FACT-A: Primary failover region is eu-central-2."),
                (0.8, "CACHE-FACT-B: Maximum queue depth is 4096 messages."),
            ],
            calibration=calibration,
        )
        q1 = f"{shared_prefix}\n\nQuestion: What is the primary failover region?"
        q2 = f"{shared_prefix}\n\nQuestion: What is the maximum queue depth?"

        budget.check_can_afford(approx_local, 400, model=client.model)
        r1 = await client.chat_completion(
            [{"role": "user", "content": q1}], stream=True, reasoning_effort="low", max_tokens=400
        )
        e1 = budget.record(
            suite="throughput",
            test_name="cache_probe_cold",
            model=r1.model,
            endpoint=r1.endpoint,
            usage=r1.usage,
            ttft_any_s=r1.timing.ttft_any_s,
            ttft_answer_s=r1.timing.ttft_answer_s,
            total_s=r1.timing.total_s,
            tps_completion=r1.timing.tps_completion(r1.usage),
            status="ok",
        )

        budget.check_can_afford(approx_local, 400, model=client.model)
        r2 = await client.chat_completion(
            [{"role": "user", "content": q2}], stream=True, reasoning_effort="low", max_tokens=400
        )
        e2 = budget.record(
            suite="throughput",
            test_name="cache_probe_warm",
            model=r2.model,
            endpoint=r2.endpoint,
            usage=r2.usage,
            ttft_any_s=r2.timing.ttft_any_s,
            ttft_answer_s=r2.timing.ttft_answer_s,
            total_s=r2.timing.total_s,
            tps_completion=r2.timing.tps_completion(r2.usage),
            status="ok",
        )
        caching_result = {
            "cold_prompt_tokens": r1.usage.prompt_tokens,
            "cold_cached_tokens": r1.usage.cached_tokens,
            "cold_ttft_s": r1.timing.ttft_any_s,
            "cold_cost_usd": e1.cost_usd,
            "warm_prompt_tokens": r2.usage.prompt_tokens,
            "warm_cached_tokens": r2.usage.cached_tokens,
            "warm_cache_hit_ratio": (
                r2.usage.cached_tokens / r2.usage.prompt_tokens if r2.usage.prompt_tokens else 0.0
            ),
            "warm_ttft_s": r2.timing.ttft_any_s,
            "warm_cost_usd": e2.cost_usd,
        }

    # 4. Optional 4M Hard Boundary Test (~3.96M accepted vs ~4.08M rejected)
    boundary_result: dict[str, Any] | None = None
    if include_boundary:
        boundary_result = {}
        await _pace_tpm(3_960_000)
        ok_text, ok_local = build_salted_haystack(
            3_960_000,
            seed=4001,
            unique_salt=f"bound-ok-{run_id}",
            needles=[(0.95, "BOUNDARY-CODE: ALPHA-4000K.")],
            calibration=calibration,
        )
        budget.check_can_afford(ok_local, 250, model=client.model)
        try:
            r_ok = await client.chat_completion(
                [{"role": "user", "content": f"{ok_text}\n\nWhat is the BOUNDARY-CODE?"}],
                stream=True,
                reasoning_effort="low",
                max_tokens=300,
            )
            e_ok = budget.record(
                suite="throughput",
                test_name="boundary_near_4m",
                model=r_ok.model,
                endpoint=r_ok.endpoint,
                usage=r_ok.usage,
                ttft_any_s=r_ok.timing.ttft_any_s,
                ttft_answer_s=r_ok.timing.ttft_answer_s,
                total_s=r_ok.timing.total_s,
                tps_completion=r_ok.timing.tps_completion(r_ok.usage),
                status="ok",
            )
            boundary_result["near_4m"] = {
                "accepted": True,
                "prompt_tokens": r_ok.usage.prompt_tokens,
                "recalled_code": "ALPHA-4000K" in r_ok.answer_text,
                "ttft_any_s": r_ok.timing.ttft_any_s,
                "cost_usd": e_ok.cost_usd,
            }
        except SubQAPIError as exc:
            boundary_result["near_4m"] = {
                "accepted": False,
                "status_code": exc.status_code,
                "error": exc.message,
            }

        over_text, _ = build_salted_haystack(
            4_080_000,
            seed=4002,
            unique_salt=f"bound-over-{run_id}",
            calibration=calibration,
        )
        try:
            r_over = await client.chat_completion(
                [{"role": "user", "content": f"{over_text}\n\nReply OK."}],
                stream=False,
                reasoning_effort="low",
                max_tokens=100,
            )
            boundary_result["over_4m"] = {
                "rejected": False,
                "prompt_tokens": r_over.usage.prompt_tokens,
            }
        except SubQAPIError as exc:
            boundary_result["over_4m"] = {
                "rejected": exc.status_code == 400,
                "status_code": exc.status_code,
                "error_type": exc.error_type,
                "message": exc.message,
            }

    scaling_fit = fit_ttft_scaling_exponent(samples)
    summary = {
        "preset": preset,
        "samples": [asdict(s) for s in samples],
        "scaling_fit": scaling_fit,
        "burst_tps": burst_results,
        "caching": caching_result,
        "boundary": boundary_result,
    }
    out_path = results_dir / "throughput_scaling.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
