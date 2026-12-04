"""Generate standalone multi-series XY line charts (1 chart per PNG/SVG) from benchmark JSONs."""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "subq-bench-mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def _load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_tokens(val: float, _pos: int | None = None) -> str:
    if val >= 1_000_000:
        m = val / 1_000_000
        return f"{m:.1f}M" if m % 1 else f"{int(m)}M"
    if val >= 1_000:
        return f"{int(round(val / 1_000))}K"
    return str(int(val))


def _apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#111c33",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#f1f5f9",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "grid.color": "#1e293b",
            "grid.linestyle": "--",
            "grid.alpha": 0.85,
            "font.size": 10.5,
            "axes.titlesize": 13.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.tight_layout()
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, svg_path


def _plot_ttft_scaling(throughput: dict[str, Any], ruler: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(11.0, 6.4), dpi=200)
    cold_samples = [s for s in (throughput.get("samples") or []) if s.get("run_kind") == "cold"]
    if cold_samples:
        xs_c = [s["prompt_tokens"] for s in cold_samples]
        ys_c = [s["ttft_answer_s"] for s in cold_samples]
        ax.plot(
            xs_c, ys_c, marker="o", markersize=7.5, linewidth=2.5, color="#38bdf8",
            label="Cold Uncached TTFT (measured)",
        )
        for x, y in zip(xs_c, ys_c):
            offset, ha = ((-16, 7), "right") if y >= 40 else ((0, 9), "center")
            ax.annotate(f"{y:.1f}s", (x, y), textcoords="offset points", xytext=offset,
                        ha=ha, fontsize=9, color="#bae6fd")

    ruler_rows = ruler.get("results") or []
    if ruler_rows:
        by_sz: dict[int, list[float]] = defaultdict(list)
        by_tok: dict[int, list[int]] = defaultdict(list)
        for r in ruler_rows:
            if r.get("ttft_any_s") is not None:
                by_sz[r["context_target"]].append(r["ttft_any_s"])
                by_tok[r["context_target"]].append(r["prompt_tokens"])
        rx = [float(np.mean(by_tok[k])) for k in sorted(by_sz)]
        ry = [float(np.mean(by_sz[k])) for k in sorted(by_sz)]
        ax.plot(
            rx, ry, marker="s", markersize=7, linewidth=2.1, linestyle="--", color="#2dd4bf",
            label="RULER Mean TTFT (7 tasks/tier)",
        )

    ax.plot(
        [1_000_000, 4_000_000], [10.28, 45.0],
        marker="*", markersize=13, linewidth=2.0, linestyle=":", color="#fbbf24",
        label="Published Claim (10.28s @ 1M, <45s @ 4M)",
    )
    ax.axhline(45.0, color="#f87171", linestyle="-.", linewidth=1.4, label="45s @ 4M Claim Ceiling")
    ax.axvspan(3_850_000, 4_700_000, color="#ef4444", alpha=0.15, label="Free-Tier 429 TPM Wall (>=3.85M)")

    fit = throughput.get("scaling_fit") or {}
    if fit.get("fitted"):
        ax.text(
            0.025, 0.94,
            f"SSA Power-Law Fit (32K-3.52M): alpha = {fit['exponent_alpha']:.3f}  (R^2 = {fit['r_squared']:.3f})\n"
            "Sublinear Scaling: PASS  |  Absolute TTFT: SLOWER (>45s at >=2M)",
            transform=ax.transAxes,
            va="top",
            fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#0f172a", edgecolor="#334155", alpha=0.94),
            color="#e2e8f0",
        )

    ax.set_xscale("log")
    ax.set_xlim(3_000, 4_800_000)
    ax.set_ylim(0, 82)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_fmt_tokens))
    ax.set_title("SubQ Savant: TTFT & Subquadratic Scaling vs. Context Length")
    ax.set_xlabel("Prompt Tokens (log scale)")
    ax.set_ylabel("Time to First Token (seconds)")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", bbox_to_anchor=(0.015, 0.78), fontsize=9, framealpha=0.92)
    return _save_fig(fig, out_dir, "01_ttft_scaling_xy")


def _plot_throughput_tps(throughput: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(11.0, 6.4), dpi=200)
    cold_samples = [s for s in (throughput.get("samples") or []) if s.get("run_kind") == "cold"]
    if cold_samples:
        xs_t = [s["prompt_tokens"] for s in cold_samples]
        ys_ans = [s["tps_answer_only"] for s in cold_samples]
        ys_e2e = [s["tps_end_to_end"] for s in cold_samples]
        ax.plot(
            xs_t, ys_ans, marker="o", markersize=7.5, linewidth=2.5, color="#c084fc",
            label="Answer Streaming TPS (measured)",
        )
        ax.plot(
            xs_t, ys_e2e, marker="^", markersize=7.5, linewidth=2.1, linestyle="--", color="#fb923c",
            label="End-to-End TPS (incl. TTFT & reasoning)",
        )
        for x, y in zip(xs_t, ys_ans):
            offset = (10, 6) if 60 <= y <= 150 else (0, 9)
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=offset,
                        ha="center", fontsize=8.8, color="#e9d5ff")

    ax.plot(
        [150, 220], [247.9, 203.4], marker="D", markersize=7.5, linewidth=0, color="#34d399",
        label="Clean Burst Essay (low=247.9, high=203.4 tok/s)",
    )
    ax.plot(
        [150], [290.3], marker="P", markersize=9.5, linewidth=0, color="#f472b6",
        label="Reasoning-Only Burst Peak (290.3 tok/s, low)",
    )
    ax.annotate("290.3", (150, 290.3), textcoords="offset points", xytext=(10, 2), fontsize=8.8, color="#fbcfe8")
    ax.annotate("247.9", (150, 247.9), textcoords="offset points", xytext=(10, 2), fontsize=8.8, color="#a7f3d0")
    ax.annotate("203.4", (220, 203.4), textcoords="offset points", xytext=(10, -4), fontsize=8.8, color="#a7f3d0")

    ax.axhline(386.0, color="#f87171", linestyle="-.", linewidth=1.8, label="Published Claim: 386 tok/s")
    ax.text(
        0.025, 0.94,
        "Short-Context Peak: 258.8 answer / 290.3 e2e tok/s\n"
        "Multi-M Context Decode: 22.3 - 35.9 tok/s  (BELOW 386 CLAIM)",
        transform=ax.transAxes,
        va="top",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#0f172a", edgecolor="#334155", alpha=0.94),
        color="#fecaca",
    )

    ax.set_xscale("log")
    ax.set_xlim(100, 5_000_000)
    ax.set_ylim(0, 440)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_fmt_tokens))
    ax.set_title("SubQ Savant: Output Throughput (tok/s) vs. Context Length")
    ax.set_xlabel("Prompt Tokens (log scale)")
    ax.set_ylabel("Tokens / Second (tok/s)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)
    return _save_fig(fig, out_dir, "02_throughput_tps_xy")


def _plot_accuracy_vs_claims(
    ruler: dict[str, Any],
    ssa: dict[str, Any],
    coding_swe: dict[str, Any],
    padded_swe: dict[str, Any],
    lb: dict[str, Any],
    aalcr: dict[str, Any],
    deepswe: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=200)

    ruler_rows = ruler.get("results") or []
    if ruler_rows:
        r_by_sz: dict[int, list[float]] = defaultdict(list)
        r_by_tok: dict[int, list[int]] = defaultdict(list)
        for r in ruler_rows:
            r_by_sz[r["context_target"]].append(r["score"] * 100.0)
            r_by_tok[r["context_target"]].append(r["prompt_tokens"])
        ax.plot(
            [float(np.mean(r_by_tok[k])) for k in sorted(r_by_sz)],
            [float(np.mean(r_by_sz[k])) for k in sorted(r_by_sz)],
            marker="o", markersize=8, linewidth=2.5, color="#4ade80",
            label="RULER 7-Task Avg (100.0% up to 3.52M)",
        )

    ssa_rows = ssa.get("results") or []
    if ssa_rows:
        s_by_sz: dict[int, list[float]] = defaultdict(list)
        s_by_tok: dict[int, list[int]] = defaultdict(list)
        for r in ssa_rows:
            s_by_sz[r["context_target"]].append(100.0 if r["passed"] else 0.0)
            s_by_tok[r["context_target"]].append(r["prompt_tokens"])
        ax.plot(
            [float(np.mean(s_by_tok[k])) for k in sorted(s_by_sz)],
            [float(np.mean(s_by_sz[k])) for k in sorted(s_by_sz)],
            marker="s", markersize=7.5, linewidth=2.2, linestyle="--", color="#22d3ee",
            label="SSA Stress Tests (100.0% @ 128K & 1M)",
        )

    swe_x, swe_y = [], []
    if coding_swe.get("results"):
        swe_x.append(float(np.mean([r["prompt_tokens"] for r in coding_swe["results"]])))
        swe_y.append(coding_swe["pass_rate"] * 100.0)
    if padded_swe.get("swe_results"):
        swe_x.append(float(np.mean([r["prompt_tokens"] for r in padded_swe["swe_results"]])))
        swe_y.append(padded_swe["swe_pass_rate"] * 100.0)
    if swe_x:
        ax.plot(
            swe_x, swe_y, marker="^", markersize=8, linewidth=2.1, linestyle="-.", color="#60a5fa",
            label="Local Multi-File SWE (100% @ 592 & 1.14M tok)",
        )

    lb_rows = lb.get("results") or []
    if lb_rows:
        b_tok: dict[str, list[int]] = defaultdict(list)
        b_acc: dict[str, list[float]] = defaultdict(list)
        for r in lb_rows:
            b_tok[r["length"]].append(r["prompt_tokens"])
            b_acc[r["length"]].append(100.0 if r["passed"] else 0.0)
        order = sorted(b_tok.keys(), key=lambda k: np.mean(b_tok[k]))
        lx = [float(np.mean(b_tok[k])) for k in order]
        ly = [float(np.mean(b_acc[k])) for k in order]
        ax.plot(
            lx, ly, marker="D", markersize=7.5, linewidth=2.4, color="#fbbf24",
            label=f"LongBench-v2 by Length (overall {lb.get('accuracy', 0)*100:.1f}%)",
        )
        for k, x, y in zip(order, lx, ly):
            ax.annotate(f"{k}: {y:.1f}%", (x, y), textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=8.3, color="#fde68a")

    if aalcr.get("results"):
        aa_mean_tok = float(np.mean([r["prompt_tokens"] for r in aalcr["results"]]))
        ax.plot(
            [aa_mean_tok], [77.5], marker="v", markersize=9.5, linewidth=0, color="#f472b6",
            label="AA-LCR Factual Audit (77.5%; 52.5% strict)",
        )
        ax.annotate("AA-LCR 77.5%", (aa_mean_tok, 77.5), textcoords="offset points", xytext=(-10, -3),
                    ha="right", fontsize=8.5, color="#fbcfe8")

    if deepswe.get("trials"):
        ds_mean_peak = float(np.mean([t["peak_context_tokens"] for t in deepswe["trials"]]))
        ds_pass = sum(t["reward"] for t in deepswe["trials"]) / len(deepswe["trials"]) * 100.0
        ax.plot(
            [ds_mean_peak], [ds_pass], marker="X", markersize=10, linewidth=0, color="#fb7185",
            label=f"Official DeepSWE n=12 ({ds_pass:.1f}% pass@1; 97.2% F2P)",
        )
        ax.annotate(f"DeepSWE {ds_pass:.1f}%", (ds_mean_peak, ds_pass), textcoords="offset points",
                    xytext=(10, -4), ha="left", fontsize=8.5, color="#fda4af")

    claim_pts = [
        (86_000, 84.5, "Claim: AA-LCR 84.5%", (-10, 3), "right"),
        (111_000, 66.4, "Claim: DeepSWE 66.4%", (-10, 4), "right"),
        (300_000, 68.0, "Claim: LBv2 68.0%", (10, -5), "left"),
        (4_000_000, 92.6, "Claim: RULER 92.6%", (-10, 3), "right"),
    ]
    ax.plot(
        [p[0] for p in claim_pts], [p[1] for p in claim_pts],
        marker="*", markersize=13, linewidth=0, color="#ffffff", markeredgecolor="#f59e0b",
        label="Published Benchmark Claims (stars)",
    )
    for cx, cy, clbl, offset, ha in claim_pts:
        ax.annotate(clbl, (cx, cy), textcoords="offset points", xytext=offset,
                    ha=ha, fontsize=8.5, color="#fef08a")

    ax.set_xscale("log")
    ax.set_xlim(350, 5_200_000)
    ax.set_ylim(38, 108)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(_fmt_tokens))
    ax.set_title("SubQ Savant: Accuracy (%) Across Context & Benchmarks vs. Claims")
    ax.set_xlabel("Prompt / Peak Context Tokens (log scale)")
    ax.set_ylabel("Accuracy / Pass Rate (%)")
    ax.grid(True, which="both")
    ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.56), fontsize=8.6, framealpha=0.92)
    return _save_fig(fig, out_dir, "03_accuracy_vs_claims_xy")


def _plot_agent_loop_caching(agent_loop: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(11.0, 6.4), dpi=200)
    chat_t = agent_loop.get("chat_completions") or []
    resp_t = agent_loop.get("responses_api") or []
    if chat_t and resp_t:
        turns = [t["turn"] for t in chat_t]
        chat_lat = [t["total_s"] for t in chat_t]
        resp_lat = [t["total_s"] for t in resp_t]
        chat_cost_mc = [t["cost_usd"] * 1000.0 for t in chat_t]
        resp_cost_mc = [t["cost_usd"] * 1000.0 for t in resp_t]

        l1 = ax.plot(
            turns, chat_lat, marker="o", markersize=7.5, linewidth=2.5, color="#38bdf8",
            label="Chat Completions Latency (s)",
        )
        l2 = ax.plot(
            turns, resp_lat, marker="s", markersize=7.5, linewidth=2.1, linestyle="--", color="#2dd4bf",
            label="Stateful Responses Latency (s)",
        )
        ax.set_ylabel("Turn Latency (seconds)")
        ax.set_ylim(0, 18)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_color("#334155")
        ax_r.tick_params(axis="y", colors="#fbbf24")
        ax_r.set_ylabel("Cost per Turn (millidollars, m$)", color="#fbbf24")
        l3 = ax_r.plot(
            turns, chat_cost_mc, marker="^", markersize=7.5, linewidth=2.1, linestyle="-.", color="#fbbf24",
            label="Chat Cost/Turn (m$, 99.98% cached T2-T6)",
        )
        l4 = ax_r.plot(
            turns, resp_cost_mc, marker="D", markersize=6.5, linewidth=1.8, linestyle=":", color="#f472b6",
            label="Responses Cost/Turn (m$, 99.97% cached)",
        )
        ax_r.set_ylim(0, 48)

        ax.annotate(
            "Cold Turn 1: $0.0409 (14.8s)", (1, chat_lat[0]),
            textcoords="offset points", xytext=(10, 6), fontsize=9, color="#bae6fd",
        )
        ax_r.annotate(
            "Cached T2-T6: $0.0041/turn (-90% cost, 6/6 recall)", (4, chat_cost_mc[3]),
            textcoords="offset points", xytext=(0, 14), ha="center", fontsize=9, color="#fde68a",
        )
        lines = l1 + l2 + l3 + l4
        ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.8, framealpha=0.92)

    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.set_title("SubQ Savant: 409K-Token 6-Turn Agent Loop (Latency & Caching Cost)")
    ax.set_xlabel("Conversation Turn (6/6 Correct on Both Endpoints)")
    ax.grid(True)
    return _save_fig(fig, out_dir, "04_agent_loop_caching_xy")


def _plot_effort_frontier(effort: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(11.0, 6.4), dpi=200)
    rows = effort.get("rows") or []
    effort_order = {"low": 1, "high": 2, "max": 3}
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    palette = {
        "dense_global_counting_250k": ("#f87171", "o", "Dense Counting (420 @ 248K tok)"),
        "temporal_override_250k": ("#38bdf8", "s", "Temporal Override (247K tok)"),
        "swe_ttl_lru_eviction": ("#4ade80", "^", "SWE ttl_lru_eviction (441 tok)"),
    }
    for task_id, items in by_task.items():
        items_sorted = sorted(items, key=lambda r: effort_order.get(r["effort"], 0))
        xs = [effort_order[r["effort"]] for r in items_sorted]
        ys = [r["score"] * 100.0 for r in items_sorted]
        color, marker, label = palette.get(task_id, ("#cbd5e1", "o", task_id))
        ax.plot(xs, ys, marker=marker, markersize=8.5, linewidth=2.4, color=color, label=label)
        for x, y, r in zip(xs, ys, items_sorted):
            if task_id == "dense_global_counting_250k":
                ax.annotate(
                    f"{y:.1f}%\n({r['reasoning_tokens']:,} r-tok, {r['total_s']:.1f}s)",
                    (x, y), textcoords="offset points", xytext=(0, -26 if y > 90 else 10),
                    ha="center", fontsize=8.5, color="#fecaca",
                )
            elif task_id == "swe_ttl_lru_eviction":
                ax.annotate(
                    f"{r['reasoning_tokens']:,} r-tok ({r['total_s']:.1f}s)",
                    (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.2, color="#bbf7d0",
                )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["low", "high", "max"])
    ax.set_xlim(0.7, 3.3)
    ax.set_ylim(20, 113)
    ax.set_title("SubQ Savant: Reasoning Effort (low / high / max) Accuracy & Token Trade-off")
    ax.set_xlabel("reasoning_effort Parameter")
    ax.set_ylabel("Task Score (%)")
    ax.grid(True)
    if rows:
        ax.legend(loc="lower right", fontsize=9, framealpha=0.92)
    return _save_fig(fig, out_dir, "05_effort_frontier_xy")


def generate_xy_charts(
    results_dir: Path = Path("results"),
    out_dir: Path = Path("charts"),
) -> list[tuple[Path, Path]]:
    """Create 5 standalone multi-series XY line charts (1 chart per PNG/SVG)."""
    _apply_theme()
    throughput = _load_json(results_dir / "throughput_scaling.json") or {}
    ruler = _load_json(results_dir / "ruler.json") or {}
    ssa = _load_json(results_dir / "ssa_stress.json") or {}
    lb = _load_json(results_dir / "hf_longbench_v2.json") or {}
    aalcr = _load_json(results_dir / "hf_aalcr.json") or {}
    padded_swe = _load_json(results_dir / "padded_swe_1m.json") or {}
    coding_swe = _load_json(results_dir / "coding_swe.json") or {}
    deepswe = _load_json(results_dir / "deepswe_12.json") or {}
    agent_loop = _load_json(results_dir / "agent_loop.json") or {}
    effort = _load_json(results_dir / "effort_frontier.json") or {}

    return [
        _plot_ttft_scaling(throughput, ruler, out_dir),
        _plot_throughput_tps(throughput, out_dir),
        _plot_accuracy_vs_claims(ruler, ssa, coding_swe, padded_swe, lb, aalcr, deepswe, out_dir),
        _plot_agent_loop_caching(agent_loop, out_dir),
        _plot_effort_frontier(effort, out_dir),
    ]
