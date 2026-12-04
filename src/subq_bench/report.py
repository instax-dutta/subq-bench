"""Aggregate benchmark outputs and generate a claim-vs-measured scorecard report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _load_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def generate_markdown_report(results_dir: Path) -> str:
    """Build a Markdown comparison table against SubQ Savant's published claims."""
    conformance = _load_json(results_dir / "conformance.json")
    throughput = _load_json(results_dir / "throughput_scaling.json")
    ruler = _load_json(results_dir / "ruler.json")
    reasoning = _load_json(results_dir / "long_reasoning.json")
    swe = _load_json(results_dir / "coding_swe.json")
    ledger = _load_ledger(results_dir / "ledger.jsonl")

    total_cost = sum(float(r.get("cost_usd", 0.0)) for r in ledger)
    total_in = sum(int(r.get("prompt_tokens", 0)) for r in ledger)
    total_cached = sum(int(r.get("cached_tokens", 0)) for r in ledger)
    total_out = sum(int(r.get("completion_tokens", 0)) for r in ledger)
    total_reason = sum(int(r.get("reasoning_tokens", 0)) for r in ledger)

    lines = [
        "# SubQ Savant Independent Benchmark Report",
        "",
        "## Spend & Token Accounting Reconciliation",
        f"- **API Requests Logged:** {len(ledger)}",
        f"- **Total Prompt Tokens:** {total_in:,} (Cached: {total_cached:,})",
        f"- **Total Output Tokens:** {total_out:,} (Reasoning: {total_reason:,})",
        f"- **Expected Cost (@ $0.10/1M in, $0.01/1M cached, $0.50/1M out):** **${total_cost:.4f}**",
        "  *(Compare this total directly against your SubQ Console billing delta to verify the no-long-context-premium claim.)*",
        "",
        "## Claim-by-Claim Verification Matrix",
        "",
        "| Claim | Target | Measured | Status |",
        "|---|---|---|---|",
    ]

    # Context boundary & 4M claim
    boundary_str = "Not run"
    boundary_status = "PENDING"
    if throughput and throughput.get("boundary"):
        b = throughput["boundary"]
        near = b.get("near_4m") or {}
        over = b.get("over_4m") or {}
        boundary_str = (
            f"~3.96M accepted={near.get('accepted')} (tok={near.get('prompt_tokens')}, "
            f"recall={near.get('recalled_code')}); >4M rejected={over.get('rejected')}"
        )
        boundary_status = "VERIFIED" if near.get("accepted") and near.get("recalled_code") else "CHECK"
    lines.append(f"| 4M Context Window | 4,000,000 tokens | {boundary_str} | {boundary_status} |")

    # TTFT @ 1M and 4M + scaling exponent
    ttft_str = "Not run"
    ttft_status = "PENDING"
    scale_str = "Not run"
    scale_status = "PENDING"
    tps_str = "Not run"
    tps_status = "PENDING"
    if throughput:
        samples = throughput.get("samples") or []
        s_1m = [s for s in samples if s["target_tokens"] >= 900_000 and s["target_tokens"] <= 1_200_000]
        s_4m = [s for s in samples if s["target_tokens"] >= 3_500_000]
        parts = []
        if s_1m and s_1m[-1].get("ttft_any_s") is not None:
            parts.append(f"1M={s_1m[-1]['ttft_any_s']:.2f}s")
        if s_4m and s_4m[-1].get("ttft_any_s") is not None:
            v = s_4m[-1]["ttft_any_s"]
            parts.append(f"~4M={v:.2f}s (ans={s_4m[-1].get('ttft_answer_s') or 0:.2f}s)")
            ttft_status = "PASS (<45s)" if v < 45.0 else "SLOWER (>=45s)"
        if parts:
            ttft_str = ", ".join(parts)

        fit = throughput.get("scaling_fit") or {}
        if fit.get("fitted"):
            alpha = fit["exponent_alpha"]
            scale_str = f"alpha={alpha:.2f} (R^2={fit['r_squared']:.3f}, {fit['interpretation']})"
            scale_status = "PASS" if alpha <= 1.25 else "CHECK"

        bursts = throughput.get("burst_tps") or []
        ans_vals = [
            s["tps_answer_only"]
            for s in (samples + bursts)
            if s.get("tps_answer_only") and s["tps_answer_only"] < 5_000
        ]
        e2e_vals = [b["tps_end_to_end"] for b in bursts if b.get("tps_end_to_end")]
        if ans_vals or e2e_vals:
            peak_ans = max(ans_vals) if ans_vals else None
            peak_e2e = max(e2e_vals) if e2e_vals else None
            parts_tps = []
            if peak_ans is not None:
                parts_tps.append(f"peak_answer={peak_ans:.1f} tok/s")
            if peak_e2e is not None:
                parts_tps.append(f"burst_e2e={', '.join(f'{v:.1f}' for v in e2e_vals)} tok/s")
            tps_str = "; ".join(parts_tps)
            best = max([v for v in (peak_ans, peak_e2e) if v is not None])
            tps_status = "PASS" if best >= 300 else "BELOW_CLAIM"

    lines.append(f"| TTFT (<45s @ 4M; ~10.3s @ 1M) | <45s @ 4M | {ttft_str} | {ttft_status} |")
    lines.append(f"| Subquadratic Scaling (SSA) | alpha ~ 1.0 | {scale_str} | {scale_status} |")
    lines.append(f"| Output Throughput | 386 tok/s | {tps_str} | {tps_status} |")

    # RULER
    ruler_str = "Not run"
    ruler_status = "PENDING"
    if ruler:
        by_sz = ruler.get("by_context_size") or {}
        sz_summary = ", ".join(f"{k}:{v*100:.1f}%" for k, v in by_sz.items())
        ruler_str = f"overall={ruler.get('overall_score', 0)*100:.1f}% ({sz_summary})"
        ruler_status = "MEASURED"
    lines.append(f"| RULER @ 4M | 92.6% | {ruler_str} | {ruler_status} |")

    # Long Reasoning
    reason_str = "Not run"
    reason_status = "PENDING"
    if reasoning:
        reason_str = f"{reasoning['passed']}/{reasoning['total']} ({reasoning['pass_rate']*100:.1f}% @ {reasoning['context_tokens_target']:,} tok)"
        reason_status = "MEASURED"
    lines.append(f"| Multi-Doc Long Reasoning | High accuracy | {reason_str} | {reason_status} |")

    # Coding / SWE
    swe_str = "Not run"
    swe_status = "PENDING"
    if swe:
        swe_str = f"{swe['passed']}/{swe['total']} ({swe['pass_rate']*100:.1f}%)"
        swe_status = "MEASURED"
    lines.append(f"| Single-Shot Repo SWE | 66.4% DeepSWE (agentic) | {swe_str} | {swe_status} |")

    if conformance:
        lines.extend(["", "## API Conformance Checks", ""])
        for c in conformance:
            mark = "PASS" if c.get("passed") else "FAIL"
            lines.append(f"- **[{mark}] `{c['name']}`**: {c['details']}")

    if throughput and throughput.get("caching"):
        c = throughput["caching"]
        lines.extend(
            [
                "",
                "## Prompt Caching Check",
                f"- Cold: {c['cold_prompt_tokens']:,} tokens (cached={c['cold_cached_tokens']:,}), TTFT={c['cold_ttft_s']}s, cost=${c['cold_cost_usd']:.5f}",
                f"- Warm: {c['warm_prompt_tokens']:,} tokens (cached={c['warm_cached_tokens']:,}, hit={c['warm_cache_hit_ratio']*100:.1f}%), TTFT={c['warm_ttft_s']}s, cost=${c['warm_cost_usd']:.5f}",
            ]
        )

    report_md = "\n".join(lines) + "\n"
    (results_dir / "report.md").write_text(report_md, encoding="utf-8")
    return report_md
