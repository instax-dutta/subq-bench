"""Suite 3: RULER-style Long-Context Evaluation (up to 4M tokens).

Implements all 4 RULER categories across 7 deterministic synthetic tasks:
1. Retrieval: niah_single, niah_multikey, niah_multivalue, niah_multiquery
2. Multi-hop Tracing: variable_tracking
3. Aggregation: common_words_extraction
4. Question Answering: qa_distractor
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from subq_bench.budget import BudgetTracker
from subq_bench.client import SubQClient
from subq_bench.pricing import estimate_cost_usd
from subq_bench.tokens import TokenCalibration, build_salted_haystack

ALL_RULER_TASKS = [
    "niah_single",
    "niah_multikey",
    "niah_multivalue",
    "niah_multiquery",
    "variable_tracking",
    "common_words_extraction",
    "qa_distractor",
]

RULER_PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {"sizes": [16_000, 64_000], "tasks": ALL_RULER_TASKS, "trials": 1},
    "scaling": {
        "sizes": [128_000, 512_000, 1_000_000, 3_500_000],
        "tasks": ALL_RULER_TASKS,
        "trials": 1,
    },
    "4m_claim": {"sizes": [3_500_000], "tasks": ALL_RULER_TASKS, "trials": 1},
}

_KEY_WORDS = [
    "amber-falcon", "cobalt-harbor", "velvet-canyon", "silver-lantern",
    "crimson-meadow", "quartz-compass", "indigo-beacon", "emerald-summit",
    "ochre-glacier", "onyx-sparrow", "topaz-fjord", "basalt-orchard",
]

_COMMON_WORDS = [
    "zenith", "horizon", "meridian", "catalyst", "dynamo",
    "solstice", "vermilion", "cascade", "monolith", "paragon",
]

_UNCOMMON_WORDS = [
    f"artifact{i:03d}" for i in range(1, 200)
]


@dataclass
class RulerCase:
    task: str
    context_target: int
    trial: int
    prompt: str
    expected: list[str]
    grading_mode: str  # "all" | "recall" | "top_k"
    approx_local_tokens: int


@dataclass
class RulerResult:
    task: str
    context_target: int
    trial: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    score: float
    expected: list[str]
    answer_excerpt: str
    ttft_any_s: float | None
    total_s: float
    cost_usd: float


def build_ruler_case(
    task: str,
    context_target: int,
    *,
    trial: int = 0,
    calibration: TokenCalibration | None = None,
) -> RulerCase:
    """Build a deterministic RULER-style prompt and ground truth."""
    seed = (hash(task) & 0xFFFF) + context_target + trial * 97
    rng = random.Random(seed)
    salt = f"ruler-{task}-{context_target}-{trial}"

    if task == "niah_single":
        depth = [0.5, 0.15, 0.85, 0.35, 0.7][trial % 5]
        key = rng.choice(_KEY_WORDS)
        val = str(rng.randint(1_000_000, 9_999_999))
        needle = f"One of the special magic numbers for {key} is: {val}."
        haystack, approx = build_salted_haystack(
            context_target, seed=seed, unique_salt=salt, needles=[(depth, needle)], calibration=calibration
        )
        prompt = (
            f"{haystack}\n\n"
            f"Question: What is the special magic number for {key} mentioned in the text above? "
            "Reply with ONLY the 7-digit number."
        )
        return RulerCase(task, context_target, trial, prompt, [val], "all", approx)

    if task == "niah_multikey":
        keys = rng.sample(_KEY_WORDS, 4)
        vals = [str(rng.randint(1_000_000, 9_999_999)) for _ in range(4)]
        depths = [0.12, 0.37, 0.63, 0.88]
        needles = [
            (d, f"Special magic number for {k} is: {v}.")
            for d, k, v in zip(depths, keys, vals)
        ]
        target_idx = rng.randint(0, 3)
        haystack, approx = build_salted_haystack(
            context_target, seed=seed, unique_salt=salt, needles=needles, calibration=calibration
        )
        prompt = (
            f"{haystack}\n\n"
            f"Question: What is the special magic number for {keys[target_idx]}? "
            "Reply with ONLY that 7-digit number."
        )
        return RulerCase(task, context_target, trial, prompt, [vals[target_idx]], "all", approx)

    if task == "niah_multivalue":
        key = rng.choice(_KEY_WORDS)
        vals = [str(rng.randint(100_000, 999_999)) for _ in range(4)]
        depths = [0.10, 0.35, 0.65, 0.90]
        needles = [
            (d, f"An official magic number recorded for {key} is: {v}.")
            for d, v in zip(depths, vals)
        ]
        haystack, approx = build_salted_haystack(
            context_target, seed=seed, unique_salt=salt, needles=needles, calibration=calibration
        )
        prompt = (
            f"{haystack}\n\n"
            f"Question: List ALL 4 magic numbers recorded for {key} in the text above, separated by commas."
        )
        return RulerCase(task, context_target, trial, prompt, vals, "recall", approx)

    if task == "niah_multiquery":
        keys = rng.sample(_KEY_WORDS, 4)
        vals = [str(rng.randint(100_000, 999_999)) for _ in range(4)]
        depths = [0.15, 0.40, 0.65, 0.85]
        needles = [
            (d, f"Registry entry: magic number for {k} = {v}.")
            for d, k, v in zip(depths, keys, vals)
        ]
        query_indices = [0, 2, 3]
        q_keys = [keys[i] for i in query_indices]
        expected = [vals[i] for i in query_indices]
        haystack, approx = build_salted_haystack(
            context_target, seed=seed, unique_salt=salt, needles=needles, calibration=calibration
        )
        prompt = (
            f"{haystack}\n\n"
            f"Question: Provide the magic numbers for {', '.join(q_keys)} as a comma-separated list."
        )
        return RulerCase(task, context_target, trial, prompt, expected, "recall", approx)

    if task == "variable_tracking":
        # 2 chains of 4 hops each, interspersed at rising depths
        target_val = str(rng.randint(10_000, 99_999))
        distractor_val = str(rng.randint(10_000, 99_999))
        while distractor_val == target_val:
            distractor_val = str(rng.randint(10_000, 99_999))

        target_vars = ["VAR_A1", "VAR_B2", "VAR_C3", "VAR_D4"]
        dist_vars = ["VAR_X1", "VAR_Y2", "VAR_Z3", "VAR_W4"]
        needles = [
            (0.10, f"ASSIGN: {target_vars[0]} = {target_val}."),
            (0.18, f"ASSIGN: {dist_vars[0]} = {distractor_val}."),
            (0.32, f"ASSIGN: {target_vars[1]} = {target_vars[0]}."),
            (0.45, f"ASSIGN: {dist_vars[1]} = {dist_vars[0]}."),
            (0.58, f"ASSIGN: {target_vars[2]} = {target_vars[1]}."),
            (0.70, f"ASSIGN: {dist_vars[2]} = {dist_vars[1]}."),
            (0.84, f"ASSIGN: {target_vars[3]} = {target_vars[2]}."),
            (0.92, f"ASSIGN: {dist_vars[3]} = {dist_vars[2]}."),
        ]
        haystack, approx = build_salted_haystack(
            context_target, seed=seed, unique_salt=salt, needles=needles, calibration=calibration
        )
        prompt = (
            f"{haystack}\n\n"
            f"Question: Trace all variable assignments above. List EVERY variable name that evaluates to {target_val}, "
            "separated by commas."
        )
        return RulerCase(task, context_target, trial, prompt, target_vars, "recall", approx)

    if task == "common_words_extraction":
        # Pick 5 frequent target words (24 occurrences each) + 40 low-freq words (2 occurrences each)
        top_words = rng.sample(_COMMON_WORDS, 5)
        low_words = rng.sample(_UNCOMMON_WORDS, 40)
        bag = []
        for w in top_words:
            bag.extend([w] * 24)
        for w in low_words:
            bag.extend([w] * 2)
        rng.shuffle(bag)
        # Distribute word tokens as tagged list items across the haystack
        needles = []
        chunk_size = max(1, len(bag) // 20)
        for idx in range(0, len(bag), chunk_size):
            depth = 0.04 + 0.92 * (idx / len(bag))
            snippet = "WORD_STREAM: " + " ".join(bag[idx : idx + chunk_size]) + "."
            needles.append((depth, snippet))
        haystack, approx = build_salted_haystack(
            context_target, seed=seed, unique_salt=salt, needles=needles, calibration=calibration
        )
        prompt = (
            f"{haystack}\n\n"
            "Question: Across all WORD_STREAM lines in the text above, what are the 5 most frequent words? "
            "Reply with the 5 words separated by commas."
        )
        return RulerCase(task, context_target, trial, prompt, top_words, "recall", approx)

    if task == "qa_distractor":
        # 3-hop synthetic reading comprehension buried at 20%, 55%, 85%
        lead = f"Dr.Elena-Vance-{trial}"
        project = f"Project-Helios-{rng.randint(10, 99)}"
        facility = f"Facility-Kestrel-{rng.randint(100, 999)}"
        rack_code = f"RACK-{rng.randint(1000, 9999)}"
        needles = [
            (0.20, f"Personnel Memo: {lead} is the sole principal investigator assigned to {project}."),
            (0.55, f"Infrastructure Dispatch: All compute workloads for {project} were migrated to {facility}."),
            (0.85, f"Hardware Audit: {facility} houses its primary cold-storage array inside {rack_code}."),
        ]
        haystack, approx = build_salted_haystack(
            context_target, seed=seed, unique_salt=salt, needles=needles, calibration=calibration
        )
        prompt = (
            f"{haystack}\n\n"
            f"Question: Based on the memos above, which hardware rack code houses the primary cold-storage array "
            f"for the project led by {lead}? Reply with ONLY the rack code."
        )
        return RulerCase(task, context_target, trial, prompt, [rack_code], "all", approx)

    raise ValueError(f"Unknown RULER task: {task}")


def grade_ruler_answer(case: RulerCase, answer_text: str) -> float:
    """Return a deterministic score in [0.0, 1.0]."""
    norm = answer_text.lower()
    hits = 0
    for item in case.expected:
        pattern = re.escape(item.lower())
        if re.search(rf"(?<![a-z0-9_]){pattern}(?![a-z0-9_])", norm):
            hits += 1
    if case.grading_mode == "all":
        return 1.0 if hits == len(case.expected) else 0.0
    return hits / max(1, len(case.expected))


def estimate_ruler_cost(
    sizes: list[int],
    tasks: list[str],
    trials: int = 1,
    model: str = "subq-savant-1.4",
) -> float:
    total_in = sum(sizes) * len(tasks) * trials
    total_out = len(sizes) * len(tasks) * trials * 600
    return estimate_cost_usd(total_in, total_out, model=model)


async def run_ruler_suite(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    preset: str = "smoke",
    sizes: list[int] | None = None,
    tasks: list[str] | None = None,
    trials: int | None = None,
    reasoning_effort: str = "low",
    calibration: TokenCalibration | None = None,
) -> dict[str, Any]:
    """Run the RULER-style long-context evaluation suite."""
    cfg = RULER_PRESETS[preset]
    run_sizes = sizes or cfg["sizes"]
    run_tasks = tasks or cfg["tasks"]
    run_trials = trials if trials is not None else int(cfg["trials"])

    results: list[RulerResult] = []
    recent_usage: list[tuple[float, int]] = []
    tpm_ceiling = 3_400_000

    for ctx in run_sizes:
        for task in run_tasks:
            for t in range(run_trials):
                while True:
                    now = time.monotonic()
                    recent_usage[:] = [(ts, tok) for ts, tok in recent_usage if now - ts < 65.0]
                    if not recent_usage or sum(tok for _, tok in recent_usage) + ctx <= tpm_ceiling:
                        break
                    await asyncio.sleep(max(1.0, 65.5 - (now - recent_usage[0][0])))

                case = build_ruler_case(task, ctx, trial=t, calibration=calibration)
                budget.check_can_afford(case.approx_local_tokens, 800, model=client.model)
                res = await client.chat_completion(
                    [{"role": "user", "content": case.prompt}],
                    stream=True,
                    reasoning_effort=reasoning_effort,
                    max_tokens=4_096,
                )
                recent_usage.append((time.monotonic(), res.usage.prompt_tokens or ctx))
                entry = budget.record(
                    suite="ruler",
                    test_name=f"{task}_{ctx}_t{t}",
                    model=res.model,
                    endpoint=res.endpoint,
                    usage=res.usage,
                    ttft_any_s=res.timing.ttft_any_s,
                    ttft_answer_s=res.timing.ttft_answer_s,
                    total_s=res.timing.total_s,
                    tps_completion=res.timing.tps_completion(res.usage),
                    status="ok",
                )
                score = grade_ruler_answer(case, res.answer_text)
                results.append(
                    RulerResult(
                        task=task,
                        context_target=ctx,
                        trial=t,
                        prompt_tokens=res.usage.prompt_tokens,
                        completion_tokens=res.usage.completion_tokens,
                        reasoning_tokens=res.usage.reasoning_tokens,
                        score=score,
                        expected=case.expected,
                        answer_excerpt=res.answer_text[:200],
                        ttft_any_s=res.timing.ttft_any_s,
                        total_s=res.timing.total_s,
                        cost_usd=entry.cost_usd,
                    )
                )

    by_size: dict[str, float] = {}
    for ctx in run_sizes:
        subset = [r.score for r in results if r.context_target == ctx]
        by_size[str(ctx)] = sum(subset) / len(subset) if subset else 0.0

    by_task: dict[str, float] = {}
    for task in run_tasks:
        subset = [r.score for r in results if r.task == task]
        by_task[task] = sum(subset) / len(subset) if subset else 0.0

    overall = sum(r.score for r in results) / len(results) if results else 0.0
    summary = {
        "preset": preset,
        "overall_score": overall,
        "by_context_size": by_size,
        "by_task": by_task,
        "results": [asdict(r) for r in results],
    }
    out_path = results_dir / "ruler.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
