"""Pricing and token cost calculation utilities for SubQ models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing for a SubQ model."""

    model_id: str
    uncached_input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float
    context_limit: int


SUBQ_PRICING: dict[str, ModelPricing] = {
    "subq-savant-1.4": ModelPricing(
        model_id="subq-savant-1.4",
        uncached_input_per_1m=0.10,
        cached_input_per_1m=0.01,
        output_per_1m=0.50,
        context_limit=4_000_000,
    ),
    "subq-savant-latest": ModelPricing(
        model_id="subq-savant-1.4",
        uncached_input_per_1m=0.10,
        cached_input_per_1m=0.01,
        output_per_1m=0.50,
        context_limit=4_000_000,
    ),
    "subq-snap-1.2": ModelPricing(
        model_id="subq-snap-1.2",
        uncached_input_per_1m=0.04,
        cached_input_per_1m=0.04,
        output_per_1m=0.00,
        context_limit=128_000,
    ),
}


@dataclass(frozen=True)
class UsageBreakdown:
    """Normalized token usage across Chat Completions and Responses APIs."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def answer_tokens(self) -> int:
        return max(0, self.completion_tokens - self.reasoning_tokens)

    @classmethod
    def from_api_usage(cls, raw: dict | None) -> UsageBreakdown:
        """Parse either Chat Completions or Responses API usage payloads."""
        if not raw:
            return cls()
        # Chat Completions shape: prompt_tokens / completion_tokens
        if "prompt_tokens" in raw or "completion_tokens" in raw:
            prompt_details = raw.get("prompt_tokens_details") or {}
            comp_details = raw.get("completion_tokens_details") or {}
            prompt_t = int(raw.get("prompt_tokens") or 0)
            comp_t = int(raw.get("completion_tokens") or 0)
            return cls(
                prompt_tokens=prompt_t,
                cached_tokens=int(prompt_details.get("cached_tokens") or 0),
                completion_tokens=comp_t,
                reasoning_tokens=int(comp_details.get("reasoning_tokens") or 0),
                total_tokens=int(raw.get("total_tokens") or (prompt_t + comp_t)),
            )
        # Responses API shape: input_tokens / output_tokens
        in_details = raw.get("input_tokens_details") or {}
        out_details = raw.get("output_tokens_details") or {}
        in_t = int(raw.get("input_tokens") or 0)
        out_t = int(raw.get("output_tokens") or 0)
        return cls(
            prompt_tokens=in_t,
            cached_tokens=int(in_details.get("cached_tokens") or 0),
            completion_tokens=out_t,
            reasoning_tokens=int(out_details.get("reasoning_tokens") or 0),
            total_tokens=int(raw.get("total_tokens") or (in_t + out_t)),
        )


def get_pricing(model: str) -> ModelPricing:
    return SUBQ_PRICING.get(model, SUBQ_PRICING["subq-savant-1.4"])


def calculate_cost_usd(usage: UsageBreakdown, model: str = "subq-savant-1.4") -> float:
    """Calculate exact USD cost under SubQ's published pricing schedule."""
    p = get_pricing(model)
    return (
        usage.uncached_prompt_tokens * p.uncached_input_per_1m
        + usage.cached_tokens * p.cached_input_per_1m
        + usage.completion_tokens * p.output_per_1m
    ) / 1_000_000.0


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    model: str = "subq-savant-1.4",
) -> float:
    """Estimate request cost prior to execution."""
    usage = UsageBreakdown(
        prompt_tokens=input_tokens,
        cached_tokens=min(cached_tokens, input_tokens),
        completion_tokens=output_tokens,
    )
    return calculate_cost_usd(usage, model=model)
