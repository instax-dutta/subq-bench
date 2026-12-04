"""Suite 7: Extended Evals — Effort Frontier, Multi-Turn Agent Loop, 1M Padded SWE, & Concurrency."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from subq_bench.budget import BudgetTracker
from subq_bench.client import SubQClient
from subq_bench.pricing import estimate_cost_usd
from subq_bench.suites.coding_swe import (
    build_builtin_swe_tasks,
    parse_file_updates,
    serialize_repo_prompt,
    verify_swe_patch,
)
from subq_bench.suites.long_reasoning import build_synthetic_reasoning_tasks, grade_reasoning_answer
from subq_bench.suites.ssa_stress import build_ssa_stress_cases, grade_ssa_stress
from subq_bench.tokens import TokenCalibration, build_salted_haystack, count_local_tokens


def estimate_effort_frontier_cost(model: str = "subq-savant-1.4") -> float:
    # 3 tasks (250K, 250K, ~1K) x 3 efforts
    return estimate_cost_usd(1_503_000, 36_000, model=model)


def estimate_agent_loop_cost(prefix_tokens: int = 400_000, turns: int = 6, model: str = "subq-savant-1.4") -> float:
    # 2 tracks x (1 cold + (turns-1) mostly cached)
    return estimate_cost_usd(prefix_tokens * 2, turns * 2 * 1_000, model=model) + estimate_cost_usd(
        prefix_tokens * (turns - 1) * 2, 0, cached_tokens=prefix_tokens * (turns - 1) * 2, model=model
    )


def estimate_padded_swe_cost(pad_tokens: int = 1_000_000, model: str = "subq-savant-1.4") -> float:
    return estimate_cost_usd(pad_tokens * 3 + 1_000_000 * 2, 20_000, model=model)


def estimate_concurrency_cost(tokens_per_req: int = 40_000, model: str = "subq-savant-1.4") -> float:
    # 1 + 4 + 8 = 13 requests
    return estimate_cost_usd(13 * tokens_per_req, 13 * 400, model=model)


async def run_effort_frontier(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    calibration: TokenCalibration | None = None,
) -> dict[str, Any]:
    """Compare reasoning_effort=(low, high, max) on counting, multi-doc override, and SWE."""
    counting_case = build_ssa_stress_cases(250_000, calibration=calibration)[1]  # dense_global_counting
    reason_task = build_synthetic_reasoning_tasks(context_tokens=250_000, calibration=calibration)[0]
    swe_task = build_builtin_swe_tasks()[2]  # ttl_lru_eviction (the one that hit 4000-tok thinking earlier)
    swe_prompt = serialize_repo_prompt(swe_task)

    rows: list[dict[str, Any]] = []
    for effort in ("low", "high", "max"):
        # 1. Dense global counting
        budget.check_can_afford(counting_case.approx_local_tokens, 4_000, model=client.model)
        r_cnt = await client.chat_completion(
            [{"role": "user", "content": counting_case.prompt}],
            stream=True,
            reasoning_effort=effort,
            max_tokens=16_000,
        )
        e_cnt = budget.record(
            suite="effort_frontier",
            test_name=f"counting_{effort}",
            model=r_cnt.model,
            endpoint=r_cnt.endpoint,
            usage=r_cnt.usage,
            ttft_any_s=r_cnt.timing.ttft_any_s,
            ttft_answer_s=r_cnt.timing.ttft_answer_s,
            total_s=r_cnt.timing.total_s,
            tps_completion=r_cnt.timing.tps_completion(r_cnt.usage),
            status="ok",
        )
        sc_cnt, ok_cnt, det_cnt = grade_ssa_stress(counting_case, r_cnt.answer_text)
        rows.append(
            {
                "task": "dense_global_counting_250k",
                "effort": effort,
                "passed": ok_cnt,
                "score": sc_cnt,
                "detail": det_cnt,
                "prompt_tokens": r_cnt.usage.prompt_tokens,
                "reasoning_tokens": r_cnt.usage.reasoning_tokens,
                "answer_tokens": r_cnt.usage.answer_tokens,
                "total_s": r_cnt.timing.total_s,
                "cost_usd": e_cnt.cost_usd,
            }
        )

        # 2. Temporal override reasoning
        budget.check_can_afford(reason_task.expected_tokens, 4_000, model=client.model)
        r_rsn = await client.chat_completion(
            [{"role": "user", "content": reason_task.prompt}],
            stream=True,
            reasoning_effort=effort,
            max_tokens=16_000,
        )
        e_rsn = budget.record(
            suite="effort_frontier",
            test_name=f"override_{effort}",
            model=r_rsn.model,
            endpoint=r_rsn.endpoint,
            usage=r_rsn.usage,
            ttft_any_s=r_rsn.timing.ttft_any_s,
            ttft_answer_s=r_rsn.timing.ttft_answer_s,
            total_s=r_rsn.timing.total_s,
            tps_completion=r_rsn.timing.tps_completion(r_rsn.usage),
            status="ok",
        )
        ok_rsn = grade_reasoning_answer(reason_task, r_rsn.answer_text)
        rows.append(
            {
                "task": "temporal_override_250k",
                "effort": effort,
                "passed": ok_rsn,
                "score": 1.0 if ok_rsn else 0.0,
                "detail": r_rsn.answer_text[:100],
                "prompt_tokens": r_rsn.usage.prompt_tokens,
                "reasoning_tokens": r_rsn.usage.reasoning_tokens,
                "answer_tokens": r_rsn.usage.answer_tokens,
                "total_s": r_rsn.timing.total_s,
                "cost_usd": e_rsn.cost_usd,
            }
        )

        # 3. SWE ttl_lru_eviction
        budget.check_can_afford(count_local_tokens(swe_prompt), 6_000, model=client.model)
        r_swe = await client.chat_completion(
            [{"role": "user", "content": swe_prompt}],
            stream=True,
            reasoning_effort=effort,
            max_tokens=16_000,
        )
        e_swe = budget.record(
            suite="effort_frontier",
            test_name=f"swe_{effort}",
            model=r_swe.model,
            endpoint=r_swe.endpoint,
            usage=r_swe.usage,
            ttft_any_s=r_swe.timing.ttft_any_s,
            ttft_answer_s=r_swe.timing.ttft_answer_s,
            total_s=r_swe.timing.total_s,
            tps_completion=r_swe.timing.tps_completion(r_swe.usage),
            status="ok",
        )
        try:
            updates = parse_file_updates(r_swe.answer_text)
            ok_swe, _, det_swe = verify_swe_patch(swe_task, updates)
        except Exception as exc:
            ok_swe, det_swe = False, str(exc)
        rows.append(
            {
                "task": "swe_ttl_lru_eviction",
                "effort": effort,
                "passed": ok_swe,
                "score": 1.0 if ok_swe else 0.0,
                "detail": det_swe[:120],
                "prompt_tokens": r_swe.usage.prompt_tokens,
                "reasoning_tokens": r_swe.usage.reasoning_tokens,
                "answer_tokens": r_swe.usage.answer_tokens,
                "total_s": r_swe.timing.total_s,
                "cost_usd": e_swe.cost_usd,
            }
        )

    out = {"rows": rows}
    (results_dir / "effort_frontier.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


async def run_agent_loop(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    prefix_tokens: int = 400_000,
    calibration: TokenCalibration | None = None,
) -> dict[str, Any]:
    """Compare 6-turn caching/latency/recall on /v1/chat/completions vs stateful /v1/responses."""
    salt = uuid.uuid4().hex[:6]
    needles = [
        (0.15, "AGENT-FACT-1: Auth service uses signing key ID `KEY-2026-ALPHA`."),
        (0.35, "AGENT-FACT-2: Rate limiter redis cluster runs on port `6389`."),
        (0.55, "AGENT-FACT-3: Billing worker batch interval is `45` seconds."),
        (0.75, "AGENT-FACT-4: Circuit breaker trips after `7` consecutive 502 errors."),
        (0.90, "AGENT-FACT-5: Canary rollout cap is `12%` of regional traffic."),
    ]
    corpus, approx = build_salted_haystack(
        prefix_tokens, seed=888, unique_salt=f"agent-{salt}", needles=needles, calibration=calibration
    )
    turns_q = [
        ("Turn 1: What signing key ID does the auth service use? Reply concisely.", "KEY-2026-ALPHA"),
        ("Turn 2: What port does the rate limiter redis cluster run on?", "6389"),
        ("Turn 3: What is the billing worker batch interval in seconds?", "45"),
        ("Turn 4: How many consecutive 502 errors trip the circuit breaker?", "7"),
        ("Turn 5: What is the canary rollout traffic percentage cap?", "12"),
        ("Turn 6: Recall all 5 exact values you found across Turns 1-5 in a single comma-separated line.", "KEY-2026-ALPHA"),
    ]

    # Track 1: Stateless Chat Completions (testing multi-turn prefix caching)
    chat_turns: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []
    for idx, (q, expected) in enumerate(turns_q, start=1):
        content = f"{corpus}\n\n{q}" if idx == 1 else q
        messages.append({"role": "user", "content": content})
        budget.check_can_afford(approx if idx == 1 else 2_000, 500, model=client.model)
        res = await client.chat_completion(
            messages, stream=True, reasoning_effort="low", max_tokens=1_500
        )
        entry = budget.record(
            suite="agent_loop",
            test_name=f"chat_turn_{idx}",
            model=res.model,
            endpoint=res.endpoint,
            usage=res.usage,
            ttft_any_s=res.timing.ttft_any_s,
            ttft_answer_s=res.timing.ttft_answer_s,
            total_s=res.timing.total_s,
            tps_completion=res.timing.tps_completion(res.usage),
            status="ok",
        )
        messages.append({"role": "assistant", "content": res.answer_text})
        ok = expected.lower() in res.answer_text.lower()
        if idx == 6:
            ok = all(v in res.answer_text for v in ("KEY-2026-ALPHA", "6389", "45", "7", "12"))
        chat_turns.append(
            {
                "turn": idx,
                "prompt_tokens": res.usage.prompt_tokens,
                "cached_tokens": res.usage.cached_tokens,
                "cache_hit_ratio": res.usage.cached_tokens / max(1, res.usage.prompt_tokens),
                "completion_tokens": res.usage.completion_tokens,
                "ttft_any_s": res.timing.ttft_any_s,
                "total_s": res.timing.total_s,
                "passed": ok,
                "cost_usd": entry.cost_usd,
            }
        )

    # Track 2: Stateful Responses API (previous_response_id)
    resp_turns: list[dict[str, Any]] = []
    prev_id: str | None = None
    for idx, (q, expected) in enumerate(turns_q, start=1):
        inp = f"{corpus}\n\n{q}" if idx == 1 else q
        budget.check_can_afford(approx if idx == 1 else 2_000, 500, model=client.model)
        res = await client.responses_create(
            inp,
            previous_response_id=prev_id,
            stream=True,
            reasoning_effort="low",
            max_output_tokens=1_500,
        )
        prev_id = res.response_id or prev_id
        entry = budget.record(
            suite="agent_loop",
            test_name=f"responses_turn_{idx}",
            model=res.model,
            endpoint=res.endpoint,
            usage=res.usage,
            ttft_any_s=res.timing.ttft_any_s,
            ttft_answer_s=res.timing.ttft_answer_s,
            total_s=res.timing.total_s,
            tps_completion=res.timing.tps_completion(res.usage),
            status="ok",
        )
        ok = expected.lower() in res.answer_text.lower()
        if idx == 6:
            ok = all(v in res.answer_text for v in ("KEY-2026-ALPHA", "6389", "45", "7", "12"))
        resp_turns.append(
            {
                "turn": idx,
                "prompt_tokens": res.usage.prompt_tokens,
                "cached_tokens": res.usage.cached_tokens,
                "cache_hit_ratio": res.usage.cached_tokens / max(1, res.usage.prompt_tokens),
                "completion_tokens": res.usage.completion_tokens,
                "ttft_any_s": res.timing.ttft_any_s,
                "total_s": res.timing.total_s,
                "passed": ok,
                "cost_usd": entry.cost_usd,
            }
        )

    out = {
        "prefix_tokens_target": prefix_tokens,
        "chat_completions": chat_turns,
        "responses_api": resp_turns,
    }
    (results_dir / "agent_loop.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


async def run_padded_swe_and_long_features(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    pad_tokens: int = 1_000_000,
    calibration: TokenCalibration | None = None,
) -> dict[str, Any]:
    """Test 3 SWE tasks buried inside 1M tokens of Python code distractors + 1M JSON/tool checks."""
    # Build ~1M tokens of realistic Python module padding (not plain prose)
    py_template = (
        "class ServiceAdapter_{idx}:\n"
        "    def __init__(self, endpoint: str, timeout_s: float = 30.0) -> None:\n"
        "        self.endpoint = endpoint\n"
        "        self.timeout_s = timeout_s\n"
        "    def compute_checksum(self, payload: bytes) -> int:\n"
        "        return sum(payload) % 65521\n"
    )
    sample_tok = count_local_tokens(py_template.format(idx=1))
    local_target = calibration.local_for_target_api(pad_tokens) if calibration else pad_tokens
    n_modules = max(10, int(local_target / max(1, sample_tok) / 8))
    padding_files: dict[str, str] = {}
    for m in range(n_modules):
        body = "\n".join(py_template.format(idx=m * 8 + j) for j in range(8))
        padding_files[f"vendor/distractor_{m:04d}.py"] = body

    swe_results: list[dict[str, Any]] = []
    recent_usage: list[tuple[float, int]] = []
    for task in build_builtin_swe_tasks():
        while True:
            now = time.monotonic()
            recent_usage[:] = [(ts, tok) for ts, tok in recent_usage if now - ts < 65.0]
            if not recent_usage or sum(tok for _, tok in recent_usage) + pad_tokens <= 3_400_000:
                break
            await asyncio.sleep(max(1.0, 65.5 - (now - recent_usage[0][0])))

        prompt = serialize_repo_prompt(task, padding_files=padding_files)
        est_in = len(prompt) // 4
        budget.check_can_afford(est_in, 4_000, model=client.model)
        res = await client.chat_completion(
            [{"role": "user", "content": prompt}],
            stream=True,
            reasoning_effort="high",
            max_tokens=8_000,
        )
        recent_usage.append((time.monotonic(), res.usage.prompt_tokens or pad_tokens))
        entry = budget.record(
            suite="padded_swe",
            test_name=f"{task.task_id}_1m",
            model=res.model,
            endpoint=res.endpoint,
            usage=res.usage,
            ttft_any_s=res.timing.ttft_any_s,
            ttft_answer_s=res.timing.ttft_answer_s,
            total_s=res.timing.total_s,
            tps_completion=res.timing.tps_completion(res.usage),
            status="ok",
        )
        try:
            updates = parse_file_updates(res.answer_text)
            passed, code, output = verify_swe_patch(task, updates)
        except Exception as exc:
            passed, code, output = False, -1, str(exc)
        swe_results.append(
            {
                "task_id": task.task_id,
                "prompt_tokens": res.usage.prompt_tokens,
                "reasoning_tokens": res.usage.reasoning_tokens,
                "passed": passed,
                "pytest_exit_code": code,
                "detail": output[:250],
                "total_s": res.timing.total_s,
                "cost_usd": entry.cost_usd,
            }
        )

    # 1M-context strict JSON schema + tool calling
    long_features: list[dict[str, Any]] = []
    h_json, l_json = build_salted_haystack(
        pad_tokens,
        seed=911,
        unique_salt="feat-1m",
        needles=[
            (0.4, "TARGET-SENSOR: station=NORD-7, temp_c=19, alert=true."),
            (0.7, "INVENTORY-ALERT: query SKU-772 at warehouse EAST-4 when asked."),
        ],
        calibration=calibration,
    )
    # Strict JSON at 1M
    budget.check_can_afford(l_json, 600, model=client.model)
    r_json = await client.chat_completion(
        [{"role": "user", "content": f"{h_json}\n\nExtract the TARGET-SENSOR reading as JSON."}],
        stream=True,
        reasoning_effort="low",
        max_tokens=1_500,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "sensor_reading",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "station": {"type": "string"},
                        "temp_c": {"type": "integer"},
                        "alert": {"type": "boolean"},
                    },
                    "required": ["station", "temp_c", "alert"],
                    "additionalProperties": False,
                },
            },
        },
    )
    e_json = budget.record(
        suite="padded_swe",
        test_name="strict_json_1m",
        model=r_json.model,
        endpoint=r_json.endpoint,
        usage=r_json.usage,
        ttft_any_s=r_json.timing.ttft_any_s,
        ttft_answer_s=r_json.timing.ttft_answer_s,
        total_s=r_json.timing.total_s,
        tps_completion=r_json.timing.tps_completion(r_json.usage),
        status="ok",
    )
    try:
        parsed = json.loads(r_json.answer_text)
        json_ok = parsed == {"station": "NORD-7", "temp_c": 19, "alert": True}
    except Exception:
        parsed = r_json.answer_text[:120]
        json_ok = False
    long_features.append(
        {
            "check": "strict_json_1m",
            "prompt_tokens": r_json.usage.prompt_tokens,
            "passed": json_ok,
            "detail": parsed,
            "cost_usd": e_json.cost_usd,
        }
    )

    # Tool call at 1M (wait 65s for TPM window)
    await asyncio.sleep(65.0)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_inventory",
                "description": "Look up SKU units in a warehouse.",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"sku": {"type": "string"}, "warehouse": {"type": "string"}},
                    "required": ["sku", "warehouse"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    budget.check_can_afford(l_json, 600, model=client.model)
    r_tc = await client.chat_completion(
        [{"role": "user", "content": f"{h_json}\n\nFollow the INVENTORY-ALERT instruction using the tool."}],
        stream=True,
        reasoning_effort="low",
        max_tokens=1_500,
        tools=tools,
    )
    e_tc = budget.record(
        suite="padded_swe",
        test_name="tool_call_1m",
        model=r_tc.model,
        endpoint=r_tc.endpoint,
        usage=r_tc.usage,
        ttft_any_s=r_tc.timing.ttft_any_s,
        ttft_answer_s=r_tc.timing.ttft_answer_s,
        total_s=r_tc.timing.total_s,
        tps_completion=r_tc.timing.tps_completion(r_tc.usage),
        status="ok",
    )
    tc_ok = bool(r_tc.tool_calls) and "SKU-772" in json.dumps(r_tc.tool_calls)
    long_features.append(
        {
            "check": "tool_call_1m",
            "prompt_tokens": r_tc.usage.prompt_tokens,
            "passed": tc_ok,
            "detail": r_tc.tool_calls,
            "cost_usd": e_tc.cost_usd,
        }
    )

    out = {
        "pad_tokens_target": pad_tokens,
        "swe_pass_rate": sum(1 for r in swe_results if r["passed"]) / max(1, len(swe_results)),
        "swe_results": swe_results,
        "long_features": long_features,
    }
    (results_dir / "padded_swe_1m.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


async def run_concurrency_sweep(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    tokens_per_req: int = 40_000,
    levels: tuple[int, ...] = (1, 4, 8),
    calibration: TokenCalibration | None = None,
) -> dict[str, Any]:
    """Measure TTFT, latency, and error rate at 1, 4, and 8 concurrent requests."""
    # Allow up to 8 concurrent in-flight requests on a dedicated client
    async with SubQClient(
        api_key=client.api_key,
        base_url=client.base_url,
        model=client.model,
        max_concurrency=max(levels),
        max_retries=1,
    ) as load_client:
        sweep: list[dict[str, Any]] = []
        for n in levels:
            prompts = []
            for i in range(n):
                txt, approx = build_salted_haystack(
                    tokens_per_req,
                    seed=5000 + n * 100 + i,
                    unique_salt=f"conc-{n}-{i}-{uuid.uuid4().hex[:4]}",
                    needles=[(0.5, f"CONC-CODE: C-{n}-{i}.")],
                    calibration=calibration,
                )
                prompts.append((f"{txt}\n\nWhat is the CONC-CODE? Reply concisely.", approx))

            budget.check_can_afford(sum(a for _, a in prompts), n * 400, model=client.model)

            async def _one(idx: int, prompt_text: str):
                try:
                    res = await load_client.chat_completion(
                        [{"role": "user", "content": prompt_text}],
                        stream=True,
                        reasoning_effort="low",
                        max_tokens=600,
                    )
                    e = budget.record(
                        suite="concurrency",
                        test_name=f"c{n}_req{idx}",
                        model=res.model,
                        endpoint=res.endpoint,
                        usage=res.usage,
                        ttft_any_s=res.timing.ttft_any_s,
                        ttft_answer_s=res.timing.ttft_answer_s,
                        total_s=res.timing.total_s,
                        tps_completion=res.timing.tps_completion(res.usage),
                        status="ok",
                    )
                    return {
                        "ok": True,
                        "ttft_any_s": res.timing.ttft_any_s,
                        "total_s": res.timing.total_s,
                        "cost_usd": e.cost_usd,
                    }
                except Exception as exc:
                    return {"ok": False, "error": str(exc)}

            t0 = time.perf_counter()
            outcomes = await asyncio.gather(*[_one(i, p) for i, (p, _) in enumerate(prompts)])
            wall_s = time.perf_counter() - t0
            oks = [o for o in outcomes if o["ok"]]
            sweep.append(
                {
                    "concurrency": n,
                    "succeeded": len(oks),
                    "failed": len(outcomes) - len(oks),
                    "wall_s": wall_s,
                    "mean_ttft_s": (sum(o["ttft_any_s"] for o in oks) / len(oks)) if oks else None,
                    "max_ttft_s": max((o["ttft_any_s"] for o in oks), default=None),
                    "errors": [o["error"] for o in outcomes if not o["ok"]],
                }
            )
            await asyncio.sleep(5.0)

    out = {"tokens_per_req": tokens_per_req, "levels": sweep}
    (results_dir / "concurrency.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
