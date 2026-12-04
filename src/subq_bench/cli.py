"""Typer CLI for running SubQ Savant independent verification suites safely within budget."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from subq_bench.budget import BudgetTracker
from subq_bench.charts import generate_xy_charts
from subq_bench.client import SubQClient
from subq_bench.report import generate_markdown_report
from subq_bench.suites.api_conformance import (
    calibrate_tokenizer,
    estimate_conformance_cost,
    run_conformance_suite,
)
from subq_bench.suites.coding_swe import estimate_swe_cost, run_swe_suite
from subq_bench.suites.extended_evals import (
    estimate_agent_loop_cost,
    estimate_concurrency_cost,
    estimate_effort_frontier_cost,
    estimate_padded_swe_cost,
    run_agent_loop,
    run_concurrency_sweep,
    run_effort_frontier,
    run_padded_swe_and_long_features,
)
from subq_bench.suites.hf_benchmarks import run_hf_aalcr, run_hf_longbench_v2
from subq_bench.suites.long_reasoning import estimate_reasoning_cost, run_long_reasoning_suite
from subq_bench.suites.ruler import ALL_RULER_TASKS, RULER_PRESETS, estimate_ruler_cost, run_ruler_suite
from subq_bench.suites.ssa_stress import estimate_ssa_stress_cost, run_ssa_stress_suite
from subq_bench.suites.throughput_scaling import (
    THROUGHPUT_PRESETS,
    estimate_throughput_cost,
    run_throughput_suite,
)
from subq_bench.tokens import TokenCalibration

app = typer.Typer(help="Independent verification & benchmark suite for SubQ Savant (subq.ai).")
console = Console()


def _load_dotenv_if_present() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _require_api_key() -> str:
    _load_dotenv_if_present()
    key = os.environ.get("SUBQ_API_KEY", "").strip()
    if not key or key == "your_subq_api_key_here":
        console.print(
            "[red]Missing SUBQ_API_KEY.[/red] Set it in your environment or copy `.env.example` to `.env`."
        )
        raise typer.Exit(code=1)
    return key


def _load_calibration(results_dir: Path) -> TokenCalibration | None:
    p = results_dir / "calibration.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return TokenCalibration(**data)
    except Exception:
        return None


@app.command()
def plan(model: str = typer.Option("subq-savant-1.4", help="Model ID for pricing estimates.")) -> None:
    """Display estimated token usage and USD cost for each suite/preset against the $15 credit."""
    table = Table(title=f"SubQ Savant Benchmark Cost Plan ({model}, $15.00 free credit)")
    table.add_column("Suite / Command", style="cyan")
    table.add_column("Preset / Scope")
    table.add_column("Est. Cost (USD)", justify="right", style="green")
    table.add_column("Claims Verified")

    rows = [
        ("run-conformance", "7 API checks + calibration", estimate_conformance_cost(model), "Endpoints, reasoning deltas, JSON schema, tools, temp=1"),
        ("run-throughput", "quick (4K..1M + burst + cache)", estimate_throughput_cost(THROUGHPUT_PRESETS["quick"], model=model), "TTFT @ 1M, 386 tok/s burst, prefix caching"),
        ("run-throughput", "standard (4K..3.85M + boundary)", estimate_throughput_cost(THROUGHPUT_PRESETS["standard"], include_boundary=True, model=model), "4M boundary, <45s TTFT @ 4M, SSA alpha, 386 tok/s"),
        ("run-ruler", "smoke (16K, 64K x 7 tasks)", estimate_ruler_cost(RULER_PRESETS["smoke"]["sizes"], ALL_RULER_TASKS, model=model), "Sanity check all 7 RULER task types"),
        ("run-ruler", "4m_claim (3.85M x 7 tasks)", estimate_ruler_cost(RULER_PRESETS["4m_claim"]["sizes"], ALL_RULER_TASKS, model=model), "92.6% RULER at ~4M context"),
        ("run-ruler", "scaling (128K..3.85M x 7 tasks)", estimate_ruler_cost(RULER_PRESETS["scaling"]["sizes"], ALL_RULER_TASKS, model=model), "RULER degradation curve up to ~4M"),
        ("run-reasoning", "200K x 3 multi-doc tasks", estimate_reasoning_cost(200_000, 3, model=model), "Temporal overrides, cross-doc math, contradictions"),
        ("run-reasoning", "1M x 3 multi-doc tasks", estimate_reasoning_cost(1_000_000, 3, model=model), "Multi-doc reasoning at 1M context"),
        ("run-swe", "3 multi-file Python repos", estimate_swe_cost(model=model), "Single-shot repo debugging + pytest verification"),
    ]
    for cmd, scope, cost, claims in rows:
        table.add_row(cmd, scope, f"${cost:.4f}", claims)
    console.print(table)
    console.print(
        "\nRecommended $15 verification strategy:\n"
        "  1) `subq-bench run-all --profile cheap --max-budget-usd 1.00` (~$0.25) to verify API key & pipeline.\n"
        "  2) `subq-bench run-all --profile full --max-budget-usd 8.00` (~$4.18) to verify 4M TTFT, 4M boundary, 4M RULER, 386 tok/s, caching, reasoning, and SWE!"
    )


@app.command("run-conformance")
def cmd_conformance(
    results_dir: Path = typer.Option(Path("results"), help="Output directory for logs & results."),
    max_budget_usd: float = typer.Option(1.00, help="Hard USD spend cap for this run."),
    dry_run: bool = typer.Option(False, help="Print estimated cost without calling API."),
) -> None:
    """Run Suite 1: API conformance & tokenizer calibration."""
    est = estimate_conformance_cost()
    console.print(f"Estimated conformance cost: [green]${est:.4f}[/green] (cap: ${max_budget_usd:.2f})")
    if dry_run:
        return
    _require_api_key()

    async def _run() -> None:
        budget = BudgetTracker(results_dir / "ledger.jsonl", max_budget_usd=max_budget_usd)
        async with SubQClient() as client:
            checks = await run_conformance_suite(client, budget, results_dir)
        for c in checks:
            tag = "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]"
            console.print(f"{tag} {c.name}: {c.details}")
        console.print(f"Session spend: ${budget.session_spent_usd:.5f}")

    asyncio.run(_run())


@app.command("run-throughput")
def cmd_throughput(
    preset: str = typer.Option("standard", help="Preset: quick | standard | 4m_focus"),
    check_boundary: bool = typer.Option(False, help="Also test ~3.96M acceptance vs >4M rejection."),
    results_dir: Path = typer.Option(Path("results"), help="Output directory."),
    max_budget_usd: float = typer.Option(4.00, help="Hard USD spend cap for this run."),
    dry_run: bool = typer.Option(False, help="Preview estimated cost without calling API."),
) -> None:
    """Run Suite 2: TTFT scaling, 386 tok/s burst TPS, caching, and optional 4M boundary."""
    if preset not in THROUGHPUT_PRESETS:
        raise typer.BadParameter(f"Unknown preset: {preset}")
    sizes = THROUGHPUT_PRESETS[preset]
    est = estimate_throughput_cost(sizes, include_boundary=check_boundary)
    console.print(f"Estimated throughput cost ({preset}): [green]${est:.4f}[/green] (cap: ${max_budget_usd:.2f})")
    if dry_run:
        return
    _require_api_key()

    async def _run() -> None:
        budget = BudgetTracker(results_dir / "ledger.jsonl", max_budget_usd=max_budget_usd)
        async with SubQClient() as client:
            cal = _load_calibration(results_dir) or await calibrate_tokenizer(
                client, budget, calibration_path=results_dir / "calibration.json"
            )
            summary = await run_throughput_suite(
                client,
                budget,
                results_dir,
                preset=preset,
                calibration=cal,
                include_boundary=check_boundary,
            )
        console.print(f"Scaling fit: {summary['scaling_fit']}")
        console.print(f"Session spend: ${budget.session_spent_usd:.4f}")

    asyncio.run(_run())


@app.command("run-ruler")
def cmd_ruler(
    preset: str = typer.Option("smoke", help="Preset: smoke | scaling | 4m_claim"),
    trials: int = typer.Option(1, help="Trials per task/size."),
    reasoning_effort: str = typer.Option("low", help="low | high | max"),
    results_dir: Path = typer.Option(Path("results"), help="Output directory."),
    max_budget_usd: float = typer.Option(6.00, help="Hard USD spend cap for this run."),
    dry_run: bool = typer.Option(False, help="Preview estimated cost without calling API."),
) -> None:
    """Run Suite 3: RULER-style long-context benchmark."""
    if preset not in RULER_PRESETS:
        raise typer.BadParameter(f"Unknown preset: {preset}")
    cfg = RULER_PRESETS[preset]
    est = estimate_ruler_cost(cfg["sizes"], cfg["tasks"], trials=trials)
    console.print(f"Estimated RULER cost ({preset}, trials={trials}): [green]${est:.4f}[/green] (cap: ${max_budget_usd:.2f})")
    if dry_run:
        return
    _require_api_key()

    async def _run() -> None:
        budget = BudgetTracker(results_dir / "ledger.jsonl", max_budget_usd=max_budget_usd)
        async with SubQClient() as client:
            cal = _load_calibration(results_dir) or await calibrate_tokenizer(
                client, budget, calibration_path=results_dir / "calibration.json"
            )
            summary = await run_ruler_suite(
                client,
                budget,
                results_dir,
                preset=preset,
                trials=trials,
                reasoning_effort=reasoning_effort,
                calibration=cal,
            )
        console.print(f"RULER overall score: {summary['overall_score']*100:.1f}%")
        console.print(f"By context size: {summary['by_context_size']}")
        console.print(f"Session spend: ${budget.session_spent_usd:.4f}")

    asyncio.run(_run())


@app.command("run-reasoning")
def cmd_reasoning(
    context_tokens: int = typer.Option(200_000, help="Target context size for multi-doc filings."),
    reasoning_effort: str = typer.Option("high", help="low | high | max"),
    results_dir: Path = typer.Option(Path("results"), help="Output directory."),
    max_budget_usd: float = typer.Option(2.00, help="Hard USD spend cap."),
    dry_run: bool = typer.Option(False, help="Preview estimated cost without calling API."),
) -> None:
    """Run Suite 4: Multi-document long-context reasoning & contradiction detection."""
    est = estimate_reasoning_cost(context_tokens=context_tokens)
    console.print(f"Estimated reasoning cost: [green]${est:.4f}[/green] (cap: ${max_budget_usd:.2f})")
    if dry_run:
        return
    _require_api_key()

    async def _run() -> None:
        budget = BudgetTracker(results_dir / "ledger.jsonl", max_budget_usd=max_budget_usd)
        async with SubQClient() as client:
            cal = _load_calibration(results_dir) or await calibrate_tokenizer(
                client, budget, calibration_path=results_dir / "calibration.json"
            )
            summary = await run_long_reasoning_suite(
                client,
                budget,
                results_dir,
                context_tokens=context_tokens,
                reasoning_effort=reasoning_effort,
                calibration=cal,
            )
        console.print(f"Reasoning pass rate: {summary['passed']}/{summary['total']} ({summary['pass_rate']*100:.1f}%)")
        console.print(f"Session spend: ${budget.session_spent_usd:.4f}")

    asyncio.run(_run())


@app.command("run-swe")
def cmd_swe(
    reasoning_effort: str = typer.Option("high", help="low | high | max"),
    results_dir: Path = typer.Option(Path("results"), help="Output directory."),
    max_budget_usd: float = typer.Option(1.00, help="Hard USD spend cap."),
    dry_run: bool = typer.Option(False, help="Preview estimated cost without calling API."),
) -> None:
    """Run Suite 5: Single-shot multi-file repo SWE bugfixes verified by pytest."""
    est = estimate_swe_cost()
    console.print(f"Estimated SWE cost: [green]${est:.4f}[/green] (cap: ${max_budget_usd:.2f})")
    if dry_run:
        return
    _require_api_key()

    async def _run() -> None:
        budget = BudgetTracker(results_dir / "ledger.jsonl", max_budget_usd=max_budget_usd)
        async with SubQClient() as client:
            summary = await run_swe_suite(
                client, budget, results_dir, reasoning_effort=reasoning_effort
            )
        console.print(f"SWE pass rate: {summary['passed']}/{summary['total']} ({summary['pass_rate']*100:.1f}%)")
        console.print(f"Session spend: ${budget.session_spent_usd:.4f}")

    asyncio.run(_run())


@app.command("run-all")
def cmd_run_all(
    profile: str = typer.Option("cheap", help="cheap (~$0.25) | full (~$4.18, includes ~4M tests)"),
    results_dir: Path = typer.Option(Path("results"), help="Output directory."),
    max_budget_usd: float = typer.Option(8.00, help="Hard USD spend cap for the whole run."),
    dry_run: bool = typer.Option(False, help="Preview total estimated cost without calling API."),
) -> None:
    """Run all suites end-to-end and generate results/report.md."""
    if profile not in ("cheap", "full"):
        raise typer.BadParameter("profile must be 'cheap' or 'full'")

    tp_preset = "quick" if profile == "cheap" else "standard"
    tp_boundary = profile == "full"
    ruler_preset = "smoke" if profile == "cheap" else "4m_claim"
    reason_ctx = 100_000 if profile == "cheap" else 1_000_000

    est = (
        estimate_conformance_cost()
        + estimate_throughput_cost(THROUGHPUT_PRESETS[tp_preset], include_boundary=tp_boundary)
        + estimate_ruler_cost(RULER_PRESETS[ruler_preset]["sizes"], ALL_RULER_TASKS)
        + estimate_reasoning_cost(context_tokens=reason_ctx)
        + estimate_swe_cost()
    )
    console.print(
        f"Profile [cyan]{profile}[/cyan] estimated total cost: [green]${est:.4f}[/green] "
        f"(cap: ${max_budget_usd:.2f})"
    )
    if dry_run:
        return
    _require_api_key()

    async def _run() -> None:
        budget = BudgetTracker(results_dir / "ledger.jsonl", max_budget_usd=max_budget_usd)
        async with SubQClient() as client:
            console.rule("1/5 API Conformance & Calibration")
            await run_conformance_suite(client, budget, results_dir)
            cal = _load_calibration(results_dir)

            console.rule("2/5 Throughput, TTFT & Scaling")
            await run_throughput_suite(
                client,
                budget,
                results_dir,
                preset=tp_preset,
                calibration=cal,
                include_boundary=tp_boundary,
            )

            console.rule("3/5 RULER Long-Context Suite")
            await run_ruler_suite(
                client, budget, results_dir, preset=ruler_preset, calibration=cal
            )

            console.rule("4/5 Multi-Document Long Reasoning")
            await run_long_reasoning_suite(
                client, budget, results_dir, context_tokens=reason_ctx, calibration=cal
            )

            console.rule("5/5 Single-Shot Repo SWE")
            await run_swe_suite(client, budget, results_dir)

        md = generate_markdown_report(results_dir)
        console.rule("Report Summary")
        console.print(md)
        console.print(f"Total session spend: [green]${budget.session_spent_usd:.4f}[/green]")

    asyncio.run(_run())


@app.command("run-extended")
def cmd_run_extended(
    results_dir: Path = typer.Option(Path("results"), help="Output directory."),
    max_budget_usd: float = typer.Option(7.50, help="Hard USD cap for extended suites."),
    dry_run: bool = typer.Option(False, help="Preview estimated cost without calling API."),
) -> None:
    """Run all extended suites: SSA stress, effort frontier, agent loop, 1M padded SWE, concurrency, LongBench-v2 & AA-LCR."""
    est = (
        estimate_ssa_stress_cost([128_000, 1_000_000])
        + estimate_effort_frontier_cost()
        + estimate_agent_loop_cost(prefix_tokens=400_000, turns=6)
        + estimate_padded_swe_cost(pad_tokens=1_000_000)
        + estimate_concurrency_cost(tokens_per_req=40_000)
        + 1.60  # est. for 15 LongBench-v2 + 25 AA-LCR questions
    )
    console.print(f"Estimated extended suites cost: [green]${est:.2f}[/green] (cap: ${max_budget_usd:.2f})")
    if dry_run:
        return
    _require_api_key()

    async def _run() -> None:
        budget = BudgetTracker(results_dir / "ledger.jsonl", max_budget_usd=max_budget_usd)
        async with SubQClient() as client:
            cal = _load_calibration(results_dir) or await calibrate_tokenizer(
                client, budget, calibration_path=results_dir / "calibration.json"
            )

            console.rule("1/6 SSA Stress Tests (128K & 1M)")
            s1 = await run_ssa_stress_suite(client, budget, results_dir, sizes=[128_000, 1_000_000], calibration=cal)
            console.print(f"SSA stress: score={s1['overall_score']*100:.1f}%, exact={s1['exact_pass_rate']*100:.1f}%, spent=${budget.session_spent_usd:.4f}")

            console.rule("2/6 Reasoning Effort Frontier (low / high / max)")
            await run_effort_frontier(client, budget, results_dir, calibration=cal)
            console.print(f"Effort frontier done. Session spent=${budget.session_spent_usd:.4f}")

            console.rule("3/6 Multi-Turn Agent Loop (Chat vs Stateful Responses @ 400K)")
            await run_agent_loop(client, budget, results_dir, prefix_tokens=400_000, calibration=cal)
            console.print(f"Agent loop done. Session spent=${budget.session_spent_usd:.4f}")

            console.rule("4/6 1M-Padded Real-Code SWE + 1M JSON/Tool Features")
            s4 = await run_padded_swe_and_long_features(client, budget, results_dir, pad_tokens=1_000_000, calibration=cal)
            console.print(f"1M Padded SWE pass_rate={s4['swe_pass_rate']*100:.1f}%, spent=${budget.session_spent_usd:.4f}")

            console.rule("5/6 Concurrency Sweep (1 / 4 / 8 parallel)")
            await run_concurrency_sweep(client, budget, results_dir, tokens_per_req=40_000, levels=(1, 4, 8), calibration=cal)
            console.print(f"Concurrency sweep done. Session spent=${budget.session_spent_usd:.4f}")

            console.rule("6/6 External HF Benchmarks (LongBench-v2 & AA-LCR)")
            lb = await run_hf_longbench_v2(client, budget, results_dir, per_length_bucket=8)
            console.print(f"LongBench-v2 ({lb['total']} items): {lb['passed']}/{lb['total']} ({lb['accuracy']*100:.1f}%), spent=${budget.session_spent_usd:.4f}")
            aa = await run_hf_aalcr(client, budget, results_dir, max_questions=40)
            console.print(f"AA-LCR ({aa['total']} items): {aa['passed']}/{aa['total']} ({aa['accuracy']*100:.1f}%), cached={aa['total_cached_tokens']:,}, spent=${budget.session_spent_usd:.4f}")

        generate_markdown_report(results_dir)
        console.print(f"[bold green]Extended run complete. Session spend: ${budget.session_spent_usd:.4f}[/bold green]")

    asyncio.run(_run())


@app.command()
def report(results_dir: Path = typer.Option(Path("results"), help="Results directory.")) -> None:
    """Generate and print results/report.md from existing run artifacts."""
    md = generate_markdown_report(results_dir)
    console.print(md)


@app.command()
def charts(
    results_dir: Path = typer.Option(Path("results"), help="Results directory."),
    out_dir: Path = typer.Option(Path("charts"), help="Chart output directory."),
) -> None:
    """Generate standalone multi-series XY line charts (1 chart per PNG/SVG)."""
    outputs = generate_xy_charts(results_dir=results_dir, out_dir=out_dir)
    for png_path, svg_path in outputs:
        console.print(f"Generated: [green]{png_path}[/green] & [green]{svg_path}[/green]")


if __name__ == "__main__":
    app()
