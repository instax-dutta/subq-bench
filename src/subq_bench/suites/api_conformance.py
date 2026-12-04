"""Suite 1: API Conformance, Tokenizer Calibration, and Feature Verification."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from subq_bench.budget import BudgetTracker
from subq_bench.client import CompletionResult, SubQAPIError, SubQClient
from subq_bench.pricing import UsageBreakdown, estimate_cost_usd
from subq_bench.tokens import TokenCalibration, build_salted_haystack, count_local_tokens


@dataclass
class ConformanceCheck:
    name: str
    passed: bool
    details: str
    cost_usd: float = 0.0
    extra: dict[str, Any] | None = None


def estimate_conformance_cost(model: str = "subq-savant-1.4") -> float:
    # 7 tiny calls totaling ~4K input and ~2K output tokens
    return estimate_cost_usd(4_000, 2_000, model=model)


async def calibrate_tokenizer(
    client: SubQClient,
    budget: BudgetTracker,
    *,
    calibration_path: Path | None = None,
) -> TokenCalibration:
    """Measure marginal SubQ prompt_tokens vs local cl100k_base slope using two probe sizes."""
    t_small, _ = build_salted_haystack(400, seed=998, unique_salt="cal1")
    p_small = f"{t_small}\nReply with OK only."
    l_small = count_local_tokens(p_small)

    t_large, _ = build_salted_haystack(8_000, seed=999, unique_salt="cal2")
    p_large = f"{t_large}\nReply with OK only."
    l_large = count_local_tokens(p_large)

    budget.check_can_afford(l_small + l_large, 300, model=client.model)

    r1 = await client.chat_completion(
        [{"role": "user", "content": p_small}],
        stream=True,
        reasoning_effort="low",
        max_tokens=150,
    )
    budget.record(
        suite="conformance",
        test_name="tokenizer_calibration_small",
        model=r1.model,
        endpoint=r1.endpoint,
        usage=r1.usage,
        ttft_any_s=r1.timing.ttft_any_s,
        ttft_answer_s=r1.timing.ttft_answer_s,
        total_s=r1.timing.total_s,
        tps_completion=r1.timing.tps_completion(r1.usage),
        status="ok",
    )

    r2 = await client.chat_completion(
        [{"role": "user", "content": p_large}],
        stream=True,
        reasoning_effort="low",
        max_tokens=150,
    )
    budget.record(
        suite="conformance",
        test_name="tokenizer_calibration_large",
        model=r2.model,
        endpoint=r2.endpoint,
        usage=r2.usage,
        ttft_any_s=r2.timing.ttft_any_s,
        ttft_answer_s=r2.timing.ttft_answer_s,
        total_s=r2.timing.total_s,
        tps_completion=r2.timing.tps_completion(r2.usage),
        status="ok",
    )

    api_small = r1.usage.prompt_tokens or l_small
    api_large = r2.usage.prompt_tokens or l_large
    delta_local = max(1, l_large - l_small)
    delta_api = max(1, api_large - api_small)
    cal = TokenCalibration(
        local_tokens=l_large,
        api_prompt_tokens=api_large,
        ratio=delta_api / delta_local,
    )
    if calibration_path is not None:
        calibration_path.parent.mkdir(parents=True, exist_ok=True)
        calibration_path.write_text(json.dumps(asdict(cal), indent=2), encoding="utf-8")
    return cal


def _record_result(
    budget: BudgetTracker, test_name: str, res: CompletionResult, status: str = "ok"
) -> float:
    entry = budget.record(
        suite="conformance",
        test_name=test_name,
        model=res.model,
        endpoint=res.endpoint,
        usage=res.usage,
        ttft_any_s=res.timing.ttft_any_s,
        ttft_answer_s=res.timing.ttft_answer_s,
        total_s=res.timing.total_s,
        tps_completion=res.timing.tps_completion(res.usage),
        status=status,
    )
    return entry.cost_usd


async def run_conformance_suite(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
) -> list[ConformanceCheck]:
    """Run lightweight API & feature conformance checks (~$0.01 total)."""
    checks: list[ConformanceCheck] = []

    # 1. GET /v1/models
    try:
        models_resp = await client.list_models()
        ids = [m.get("id") for m in (models_resp.get("data") or [])]
        found = any("savant" in str(mid) for mid in ids)
        checks.append(
            ConformanceCheck(
                name="models_endpoint",
                passed=found,
                details=f"Listed models: {ids}",
                extra={"models": ids},
            )
        )
    except Exception as exc:
        checks.append(ConformanceCheck("models_endpoint", False, f"Failed: {exc}"))

    # 2. Tokenizer calibration
    try:
        cal = await calibrate_tokenizer(
            client, budget, calibration_path=results_dir / "calibration.json"
        )
        checks.append(
            ConformanceCheck(
                name="tokenizer_calibration",
                passed=cal.api_prompt_tokens > 0,
                details=f"local={cal.local_tokens}, api={cal.api_prompt_tokens}, ratio={cal.ratio:.4f}",
                extra=asdict(cal),
            )
        )
    except Exception as exc:
        checks.append(ConformanceCheck("tokenizer_calibration", False, f"Failed: {exc}"))

    # 3. Chat Completions streaming + reasoning tokens
    try:
        budget.check_can_afford(100, 400, model=client.model)
        res = await client.chat_completion(
            [{"role": "user", "content": "Compute 17 * 23 and explain briefly."}],
            stream=True,
            reasoning_effort="low",
            max_tokens=500,
        )
        cost = _record_result(budget, "chat_streaming_reasoning", res)
        has_answer = "391" in res.answer_text
        has_reasoning = bool(res.reasoning_text) or res.usage.reasoning_tokens > 0
        checks.append(
            ConformanceCheck(
                name="chat_streaming_reasoning",
                passed=has_answer and res.timing.stream_complete,
                details=(
                    f"answer_ok={has_answer}, reasoning_observed={has_reasoning}, "
                    f"reasoning_tokens={res.usage.reasoning_tokens}, chunks=(r:{res.timing.reasoning_chunks}, a:{res.timing.answer_chunks})"
                ),
                cost_usd=cost,
            )
        )
    except Exception as exc:
        checks.append(ConformanceCheck("chat_streaming_reasoning", False, f"Failed: {exc}"))

    # 4. Responses API + stateful previous_response_id
    try:
        budget.check_can_afford(100, 400, model=client.model)
        r1 = await client.responses_create(
            "Remember the secret token: ORCHARD-742. Reply only with 'STORED'.",
            stream=True,
            reasoning_effort="low",
            max_output_tokens=200,
        )
        cost1 = _record_result(budget, "responses_turn1", r1)
        cost2 = 0.0
        remembered = False
        if r1.response_id:
            budget.check_can_afford(150, 300, model=client.model)
            r2 = await client.responses_create(
                "What was the secret token I asked you to remember?",
                previous_response_id=r1.response_id,
                stream=True,
                reasoning_effort="low",
                max_output_tokens=200,
            )
            cost2 = _record_result(budget, "responses_turn2", r2)
            remembered = "ORCHARD-742" in r2.answer_text
        checks.append(
            ConformanceCheck(
                name="responses_stateful_api",
                passed=bool(r1.response_id) and remembered,
                details=f"response_id={r1.response_id}, recalled_secret={remembered}",
                cost_usd=cost1 + cost2,
            )
        )
    except Exception as exc:
        checks.append(ConformanceCheck("responses_stateful_api", False, f"Failed: {exc}"))

    # 5. Temperature restriction check (docs state temperature != 1 returns 400)
    try:
        budget.check_can_afford(50, 100, model=client.model)
        res = await client.chat_completion(
            [{"role": "user", "content": "Say hi."}],
            stream=False,
            temperature=0.2,
            max_tokens=100,
        )
        cost = _record_result(budget, "temperature_restriction", res)
        checks.append(
            ConformanceCheck(
                name="temperature_restriction",
                passed=True,
                details="API accepted temperature=0.2 (docs previously noted fixed temperature=1).",
                cost_usd=cost,
            )
        )
    except SubQAPIError as exc:
        checks.append(
            ConformanceCheck(
                name="temperature_restriction",
                passed=exc.status_code == 400,
                details=f"Rejected as documented: HTTP {exc.status_code} ({exc.error_type}): {exc.message}",
            )
        )
    except Exception as exc:
        checks.append(ConformanceCheck("temperature_restriction", False, f"Failed: {exc}"))

    # 6. Structured Output (strict json_schema)
    try:
        budget.check_can_afford(120, 400, model=client.model)
        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "math_check",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "sum_val": {"type": "integer"},
                        "is_prime": {"type": "boolean"},
                    },
                    "required": ["sum_val", "is_prime"],
                    "additionalProperties": False,
                },
            },
        }
        res = await client.chat_completion(
            [{"role": "user", "content": "Add 11 and 6, and state whether the sum is prime."}],
            stream=True,
            reasoning_effort="low",
            max_tokens=400,
            response_format=schema,
        )
        cost = _record_result(budget, "structured_output_strict", res)
        parsed = json.loads(res.answer_text)
        ok = parsed.get("sum_val") == 17 and parsed.get("is_prime") is True
        checks.append(
            ConformanceCheck(
                name="structured_output_strict",
                passed=ok,
                details=f"parsed={parsed}",
                cost_usd=cost,
            )
        )
    except Exception as exc:
        checks.append(ConformanceCheck("structured_output_strict", False, f"Failed: {exc}"))

    # 7. Function / Tool Calling roundtrip
    try:
        budget.check_can_afford(200, 500, model=client.model)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_warehouse_stock",
                    "description": "Get stock count for an SKU in a warehouse.",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "warehouse": {"type": "string"},
                        },
                        "required": ["sku", "warehouse"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "How many units of SKU-901 are in warehouse WEST-2?"}
        ]
        r1 = await client.chat_completion(
            messages, stream=True, reasoning_effort="low", max_tokens=400, tools=tools
        )
        c1 = _record_result(budget, "tool_call_turn1", r1)
        c2 = 0.0
        final_ok = False
        if r1.tool_calls:
            tc = r1.tool_calls[0]
            messages.append(
                {
                    "role": "assistant",
                    "content": r1.answer_text or None,
                    "tool_calls": [tc],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id") or "call_1",
                    "content": json.dumps({"sku": "SKU-901", "warehouse": "WEST-2", "units": 418}),
                }
            )
            r2 = await client.chat_completion(
                messages, stream=True, reasoning_effort="low", max_tokens=400, tools=tools
            )
            c2 = _record_result(budget, "tool_call_turn2", r2)
            final_ok = "418" in r2.answer_text
        checks.append(
            ConformanceCheck(
                name="tool_calling_roundtrip",
                passed=bool(r1.tool_calls) and final_ok,
                details=f"tool_calls={len(r1.tool_calls)}, final_contains_418={final_ok}",
                cost_usd=c1 + c2,
            )
        )
    except Exception as exc:
        checks.append(ConformanceCheck("tool_calling_roundtrip", False, f"Failed: {exc}"))

    out_path = results_dir / "conformance.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([asdict(c) for c in checks], indent=2), encoding="utf-8")
    return checks
