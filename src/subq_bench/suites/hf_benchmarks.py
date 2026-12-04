"""Suite 8: External Hugging Face Benchmarks (LongBench-v2 & AA-LCR)."""

from __future__ import annotations

import asyncio
import csv
import json
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from subq_bench.budget import BudgetTracker
from subq_bench.client import SubQClient
from subq_bench.pricing import estimate_cost_usd
from subq_bench.tokens import count_local_tokens


def _extract_mc_choice(text: str) -> str | None:
    """Extract A/B/C/D answer choice from model output."""
    patterns = [
        r"(?i)final\s*answer\s*[:\-]?\s*\(?([ABCD])\)?\b",
        r"(?i)\banswer\s*(?:is|:)\s*\(?([ABCD])\)?\b",
        r"^\s*\(?([ABCD])\)?(?:\s*[\.\):\-]|$)",
        r"\b([ABCD])\b",
    ]
    for pat in patterns:
        matches = re.findall(pat, text.strip())
        if matches:
            return matches[-1].upper()
    return None


def _normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\s,;:\(\)\[\]\$\\%]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def grade_aalcr_answer(expected: str, predicted: str) -> bool:
    """Deterministic grading for short factual/numeric/list AA-LCR ground truths."""
    exp_norm = _normalize_text(expected)
    pred_norm = _normalize_text(predicted)
    if not exp_norm or not pred_norm:
        return False
    if exp_norm in pred_norm:
        return True
    # Check numeric/key tokens if multi-line or numbered list
    exp_lines = [ln.strip() for ln in expected.splitlines() if ln.strip()]
    if len(exp_lines) > 1:
        hits = 0
        for ln in exp_lines:
            cleaned = re.sub(r"^\d+[\.\)]\s*", "", ln).strip()
            nums = re.findall(r"\d+(?:\.\d+)?", cleaned)
            words = [w for w in _normalize_text(cleaned).split() if len(w) > 3]
            if all(n in pred_norm for n in nums) and (not words or any(w in pred_norm for w in words)):
                hits += 1
        if hits == len(exp_lines):
            return True
    # Numeric exactness fallback (e.g. 0.45 vs 45%)
    exp_nums = re.findall(r"\b\d+(?:\.\d+)?\b", expected)
    if exp_nums and len(exp_norm.split()) <= 4:
        return all(re.search(rf"\b{re.escape(n)}\b", pred_norm) for n in exp_nums)
    return False


async def run_hf_longbench_v2(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    per_length_bucket: int = 5,
    max_context_tokens: int = 1_500_000,
    reasoning_effort: str = "high",
) -> dict[str, Any]:
    """Evaluate balanced sample of zai-org/LongBench-v2 (short/medium/long)."""
    from datasets import load_dataset

    ds = load_dataset("zai-org/LongBench-v2", split="train")
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds:
        length_tag = row["length"]
        if len(buckets[length_tag]) >= per_length_bucket:
            if all(len(buckets[k]) >= per_length_bucket for k in ("short", "medium", "long")):
                break
            continue
        est_tok = len(row["context"]) // 4
        if est_tok <= max_context_tokens:
            buckets[length_tag].append(dict(row))

    selected = buckets["short"] + buckets["medium"] + buckets["long"]
    results: list[dict[str, Any]] = []
    recent_usage: list[tuple[float, int]] = []

    for row in selected:
        est_in = len(row["context"]) // 4 + 300
        while True:
            now = time.monotonic()
            recent_usage[:] = [(ts, tok) for ts, tok in recent_usage if now - ts < 65.0]
            if not recent_usage or sum(tok for _, tok in recent_usage) + est_in <= 3_400_000:
                break
            await asyncio.sleep(max(1.0, 65.5 - (now - recent_usage[0][0])))

        prompt = (
            f"Read the following context carefully and answer the multiple-choice question.\n\n"
            f"### CONTEXT\n{row['context']}\n\n"
            f"### QUESTION\n{row['question']}\n\n"
            f"A) {row['choice_A']}\n"
            f"B) {row['choice_B']}\n"
            f"C) {row['choice_C']}\n"
            f"D) {row['choice_D']}\n\n"
            "End your response with `Final Answer: X` where X is A, B, C, or D."
        )
        budget.check_can_afford(est_in, 3_000, model=client.model)
        res = await client.chat_completion(
            [{"role": "user", "content": prompt}],
            stream=True,
            reasoning_effort=reasoning_effort,
            max_tokens=8_000,
        )
        recent_usage.append((time.monotonic(), res.usage.prompt_tokens or est_in))
        entry = budget.record(
            suite="hf_longbench_v2",
            test_name=f"{row['length']}_{row['_id']}",
            model=res.model,
            endpoint=res.endpoint,
            usage=res.usage,
            ttft_any_s=res.timing.ttft_any_s,
            ttft_answer_s=res.timing.ttft_answer_s,
            total_s=res.timing.total_s,
            tps_completion=res.timing.tps_completion(res.usage),
            status="ok",
        )
        pred = _extract_mc_choice(res.answer_text)
        passed = pred == row["answer"].strip().upper()
        results.append(
            {
                "id": row["_id"],
                "domain": row["domain"],
                "difficulty": row["difficulty"],
                "length": row["length"],
                "prompt_tokens": res.usage.prompt_tokens,
                "reasoning_tokens": res.usage.reasoning_tokens,
                "expected": row["answer"],
                "predicted": pred,
                "passed": passed,
                "total_s": res.timing.total_s,
                "cost_usd": entry.cost_usd,
            }
        )

    by_length: dict[str, dict[str, Any]] = {}
    for k in ("short", "medium", "long"):
        sub = [r for r in results if r["length"] == k]
        by_length[k] = {
            "passed": sum(1 for r in sub if r["passed"]),
            "total": len(sub),
            "acc": sum(1 for r in sub if r["passed"]) / max(1, len(sub)),
        }

    out = {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "accuracy": sum(1 for r in results if r["passed"]) / max(1, len(results)),
        "by_length": by_length,
        "results": results,
    }
    (results_dir / "hf_longbench_v2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


async def run_hf_aalcr(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    max_questions: int = 20,
    reasoning_effort: str = "high",
) -> dict[str, Any]:
    """Evaluate sample of ArtificialAnalysis/AA-LCR grouped by document_set_id (leverages caching)."""
    from huggingface_hub import hf_hub_download

    csv_path = hf_hub_download("ArtificialAnalysis/AA-LCR", "AA-LCR_Dataset.csv", repo_type="dataset")
    zip_path = hf_hub_download(
        "ArtificialAnalysis/AA-LCR", "extracted_text/AA-LCR_extracted-text.zip", repo_type="dataset"
    )

    with open(csv_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    # Group by document_set_id so shared ~100K contexts benefit from prefix caching
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        grouped[r["document_set_id"]].append(r)

    selected_sets: list[tuple[str, list[dict[str, str]]]] = []
    count = 0
    for doc_set_id, items in grouped.items():
        if count >= max_questions:
            break
        take = items[: max(1, max_questions - count)]
        selected_sets.append((doc_set_id, take))
        count += len(take)

    results: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        name_lookup = {Path(n).name: n for n in zf.namelist()}
        all_names = zf.namelist()

        for doc_set_id, items in selected_sets:
            cat = items[0]["document_category"]
            filenames = [f.strip() for f in items[0]["data_source_filenames"].split(";") if f.strip()]
            doc_chunks: list[str] = []
            for fname in filenames:
                # Prefer exact category/doc_set_id match in zip tree
                matched = [
                    n
                    for n in all_names
                    if doc_set_id in n and Path(n).name == fname
                ]
                zname = matched[0] if matched else name_lookup.get(fname)
                if not zname:
                    continue
                txt = zf.read(zname).decode("utf-8", errors="replace")
                doc_chunks.append(f"=== DOCUMENT: {fname} ===\n{txt}")
            corpus = "\n\n".join(doc_chunks)
            est_in = int(items[0].get("input_tokens") or count_local_tokens(corpus))

            for q_idx, item in enumerate(items):
                prompt = (
                    f"{corpus}\n\n"
                    f"Question: {item['question']}\n"
                    "Provide a direct, exact answer grounded strictly in the documents above."
                )
                # First question in set is uncached; subsequent ones benefit from prefix cache
                budget.check_can_afford(est_in if q_idx == 0 else 5_000, 2_000, model=client.model)
                res = await client.chat_completion(
                    [{"role": "user", "content": prompt}],
                    stream=True,
                    reasoning_effort=reasoning_effort,
                    max_tokens=8_000,
                )
                entry = budget.record(
                    suite="hf_aalcr",
                    test_name=f"{doc_set_id}_q{item['question_id']}",
                    model=res.model,
                    endpoint=res.endpoint,
                    usage=res.usage,
                    ttft_any_s=res.timing.ttft_any_s,
                    ttft_answer_s=res.timing.ttft_answer_s,
                    total_s=res.timing.total_s,
                    tps_completion=res.timing.tps_completion(res.usage),
                    status="ok",
                )
                passed = grade_aalcr_answer(item["answer"], res.answer_text)
                results.append(
                    {
                        "document_category": cat,
                        "document_set_id": doc_set_id,
                        "question_id": item["question_id"],
                        "prompt_tokens": res.usage.prompt_tokens,
                        "cached_tokens": res.usage.cached_tokens,
                        "reasoning_tokens": res.usage.reasoning_tokens,
                        "passed": passed,
                        "expected": item["answer"],
                        "predicted_excerpt": res.answer_text[:220],
                        "total_s": res.timing.total_s,
                        "cost_usd": entry.cost_usd,
                    }
                )

    out = {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "accuracy": sum(1 for r in results if r["passed"]) / max(1, len(results)),
        "total_cached_tokens": sum(r["cached_tokens"] for r in results),
        "results": results,
    }
    (results_dir / "hf_aalcr.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
