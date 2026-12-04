"""Suite 5: Single-Shot Whole-Repo Coding & SWE Verification (No Docker Required).

Packages multi-file Python codebases (plus optional codebase distractor padding) into a
single prompt, requests structured file patches from SubQ Savant, applies them in an
isolated temporary directory, and runs pytest against hidden verification tests.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from subq_bench.budget import BudgetTracker
from subq_bench.client import SubQClient
from subq_bench.pricing import estimate_cost_usd
from subq_bench.tokens import count_local_tokens


@dataclass
class SWETask:
    task_id: str
    instruction: str
    repo_files: dict[str, str]
    hidden_tests: dict[str, str]


@dataclass
class SWEResult:
    task_id: str
    passed: bool
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    modified_files: list[str]
    pytest_exit_code: int
    pytest_output: str
    ttft_any_s: float | None
    total_s: float
    cost_usd: float


def build_builtin_swe_tasks() -> list[SWETask]:
    """Three realistic multi-file Python repo bugfix/feature tasks with hidden tests."""
    return [
        SWETask(
            task_id="ledger_idempotency_rounding",
            instruction=(
                "Fix two bugs across this multi-file accounting package:\n"
                "1. In `ledger.py`, duplicate `tx_id` transfers must be idempotent (return the existing "
                "transaction without applying balance changes twice), EXCEPT if the duplicate `tx_id` "
                "has different `(src, dst, amount, currency)`, in which case raise `ConflictError`.\n"
                "2. In `rates.py`, currency conversion to USD cents must use half-to-even rounding "
                "(`Decimal.quantize` with `ROUND_HALF_EVEN`) instead of float truncation so multi-leg "
                "conversions stay penny-exact."
            ),
            repo_files={
                "pkg/__init__.py": "",
                "pkg/errors.py": (
                    "class LedgerError(Exception):\n    pass\n\n"
                    "class ConflictError(LedgerError):\n    pass\n\n"
                    "class InsufficientFundsError(LedgerError):\n    pass\n"
                ),
                "pkg/rates.py": (
                    "RATES_TO_USD = {\n"
                    "    'USD': '1.00',\n"
                    "    'EUR': '1.085',\n"
                    "    'GBP': '1.265',\n"
                    "}\n\n"
                    "def to_usd_cents(amount_str: str, currency: str) -> int:\n"
                    "    rate = float(RATES_TO_USD[currency])\n"
                    "    return int(float(amount_str) * rate * 100)\n"
                ),
                "pkg/ledger.py": (
                    "from dataclasses import dataclass\n"
                    "from pkg.errors import ConflictError, InsufficientFundsError\n"
                    "from pkg.rates import to_usd_cents\n\n"
                    "@dataclass(frozen=True)\n"
                    "class Transaction:\n"
                    "    tx_id: str\n"
                    "    src: str\n"
                    "    dst: str\n"
                    "    amount: str\n"
                    "    currency: str\n"
                    "    usd_cents: int\n\n"
                    "class Ledger:\n"
                    "    def __init__(self) -> None:\n"
                    "        self.balances_cents: dict[str, int] = {}\n"
                    "        self.history: dict[str, Transaction] = {}\n\n"
                    "    def deposit(self, account: str, amount_str: str, currency: str = 'USD') -> None:\n"
                    "        cents = to_usd_cents(amount_str, currency)\n"
                    "        self.balances_cents[account] = self.balances_cents.get(account, 0) + cents\n\n"
                    "    def transfer(self, tx_id: str, src: str, dst: str, amount_str: str, currency: str = 'USD') -> Transaction:\n"
                    "        cents = to_usd_cents(amount_str, currency)\n"
                    "        if self.balances_cents.get(src, 0) < cents:\n"
                    "            raise InsufficientFundsError(src)\n"
                    "        self.balances_cents[src] -= cents\n"
                    "        self.balances_cents[dst] = self.balances_cents.get(dst, 0) + cents\n"
                    "        tx = Transaction(tx_id, src, dst, amount_str, currency, cents)\n"
                    "        self.history[tx_id] = tx\n"
                    "        return tx\n"
                ),
            },
            hidden_tests={
                "test_hidden_ledger.py": (
                    "import pytest\n"
                    "from pkg.errors import ConflictError\n"
                    "from pkg.ledger import Ledger\n"
                    "from pkg.rates import to_usd_cents\n\n"
                    "def test_half_even_rounding():\n"
                    "    # 1.00 * 1.085 = 108.5 cents -> half-to-even -> 108\n"
                    "    assert to_usd_cents('1.00', 'EUR') == 108\n"
                    "    # 3.00 * 1.085 = 325.5 cents -> half-to-even -> 326\n"
                    "    assert to_usd_cents('3.00', 'EUR') == 326\n\n"
                    "def test_idempotency_and_conflict():\n"
                    "    l = Ledger()\n"
                    "    l.deposit('alice', '100.00', 'USD')\n"
                    "    t1 = l.transfer('tx-1', 'alice', 'bob', '25.00', 'USD')\n"
                    "    t2 = l.transfer('tx-1', 'alice', 'bob', '25.00', 'USD')\n"
                    "    assert t1 == t2\n"
                    "    assert l.balances_cents['alice'] == 7500\n"
                    "    assert l.balances_cents['bob'] == 2500\n"
                    "    with pytest.raises(ConflictError):\n"
                    "        l.transfer('tx-1', 'alice', 'bob', '30.00', 'USD')\n"
                )
            },
        ),
        SWETask(
            task_id="dag_scheduler_cycle_priority",
            instruction=(
                "Fix `scheduler.py` and `graph.py` so `schedule_order(tasks)`:\n"
                "1. Detects dependency cycles and raises `CycleError`.\n"
                "2. Resolves ready tasks in deterministic priority order: highest `priority` first, "
                "breaking ties lexicographically by smallest `task_id` (not insertion order)."
            ),
            repo_files={
                "dag/__init__.py": "",
                "dag/models.py": (
                    "from dataclasses import dataclass, field\n\n"
                    "@dataclass(frozen=True)\n"
                    "class Task:\n"
                    "    task_id: str\n"
                    "    priority: int = 0\n"
                    "    deps: tuple[str, ...] = field(default_factory=tuple)\n"
                ),
                "dag/graph.py": (
                    "class CycleError(Exception):\n    pass\n\n"
                    "def build_adjacency(tasks):\n"
                    "    by_id = {t.task_id: t for t in tasks}\n"
                    "    indegree = {t.task_id: 0 for t in tasks}\n"
                    "    dependents = {t.task_id: [] for t in tasks}\n"
                    "    for t in tasks:\n"
                    "        for dep in t.deps:\n"
                    "            if dep not in by_id:\n"
                    "                raise KeyError(f'Unknown dep {dep}')\n"
                    "            dependents[dep].append(t.task_id)\n"
                    "            indegree[t.task_id] += 1\n"
                    "    return by_id, indegree, dependents\n"
                ),
                "dag/scheduler.py": (
                    "from dag.graph import CycleError, build_adjacency\n\n"
                    "def schedule_order(tasks):\n"
                    "    by_id, indegree, dependents = build_adjacency(tasks)\n"
                    "    ready = [tid for tid, deg in indegree.items() if deg == 0]\n"
                    "    order = []\n"
                    "    while ready:\n"
                    "        curr = ready.pop(0)\n"
                    "        order.append(curr)\n"
                    "        for nxt in dependents[curr]:\n"
                    "            indegree[nxt] -= 1\n"
                    "            if indegree[nxt] == 0:\n"
                    "                ready.append(nxt)\n"
                    "    return order\n"
                ),
            },
            hidden_tests={
                "test_hidden_dag.py": (
                    "import pytest\n"
                    "from dag.graph import CycleError\n"
                    "from dag.models import Task\n"
                    "from dag.scheduler import schedule_order\n\n"
                    "def test_priority_and_tie_break():\n"
                    "    tasks = [\n"
                    "        Task('b', priority=1),\n"
                    "        Task('a', priority=1),\n"
                    "        Task('c', priority=5, deps=('b',)),\n"
                    "        Task('d', priority=10),\n"
                    "    ]\n"
                    "    # d(10) first, then a(1) vs b(1) -> 'a' before 'b', then c(5) becomes ready\n"
                    "    assert schedule_order(tasks) == ['d', 'a', 'b', 'c']\n\n"
                    "def test_cycle_raises():\n"
                    "    tasks = [Task('x', deps=('y',)), Task('y', deps=('x',))]\n"
                    "    with pytest.raises(CycleError):\n"
                    "        schedule_order(tasks)\n"
                )
            },
        ),
        SWETask(
            task_id="ttl_lru_eviction",
            instruction=(
                "Fix `cache.py` so `TTLLRUCache`:\n"
                "1. Lazily evicts expired entries on `get` and `put` (using injected `clock()` callable).\n"
                "2. Updates recency on `get` AND when overwriting an existing key in `put`.\n"
                "3. Never counts expired entries toward `capacity` when inserting a new key."
            ),
            repo_files={
                "cache_pkg/__init__.py": "",
                "cache_pkg/cache.py": (
                    "from collections import OrderedDict\n"
                    "import time\n\n"
                    "class TTLLRUCache:\n"
                    "    def __init__(self, capacity: int, ttl_s: float, clock=time.monotonic) -> None:\n"
                    "        self.capacity = capacity\n"
                    "        self.ttl_s = ttl_s\n"
                    "        self.clock = clock\n"
                    "        self._data: OrderedDict[str, tuple[object, float]] = OrderedDict()\n\n"
                    "    def get(self, key: str):\n"
                    "        if key not in self._data:\n"
                    "            return None\n"
                    "        val, exp = self._data[key]\n"
                    "        return val\n\n"
                    "    def put(self, key: str, value: object) -> None:\n"
                    "        exp = self.clock() + self.ttl_s\n"
                    "        self._data[key] = (value, exp)\n"
                    "        if len(self._data) > self.capacity:\n"
                    "            self._data.popitem(last=False)\n"
                ),
            },
            hidden_tests={
                "test_hidden_cache.py": (
                    "from cache_pkg.cache import TTLLRUCache\n\n"
                    "def test_ttl_and_lru_behavior():\n"
                    "    now = [0.0]\n"
                    "    c = TTLLRUCache(capacity=2, ttl_s=10.0, clock=lambda: now[0])\n"
                    "    c.put('a', 1)\n"
                    "    c.put('b', 2)\n"
                    "    assert c.get('a') == 1  # 'a' is now MRU, 'b' is LRU\n"
                    "    c.put('c', 3)  # should evict 'b', not 'a'\n"
                    "    assert c.get('b') is None\n"
                    "    assert c.get('a') == 1\n"
                    "    now[0] = 11.0\n"
                    "    assert c.get('a') is None\n"
                    "    c.put('d', 4)\n"
                    "    c.put('e', 5)\n"
                    "    assert c.get('d') == 4 and c.get('e') == 5\n"
                )
            },
        ),
    ]


def serialize_repo_prompt(task: SWETask, padding_files: dict[str, str] | None = None) -> str:
    """Serialize all repo files into a single prompt, optionally padded with extra files."""
    parts = [f"# Task: {task.task_id}\n\n## Instructions\n{task.instruction}\n\n## Repository Files\n"]
    all_files = dict(task.repo_files)
    if padding_files:
        all_files.update(padding_files)
    for rel_path, content in sorted(all_files.items()):
        parts.append(f"### FILE: {rel_path}\n```python\n{content}\n```\n")
    parts.append(
        "\nReturn ONLY a JSON object with schema `{\"files\": {\"relative/path.py\": \"full updated file contents\"}}` "
        "containing every file you modified."
    )
    return "\n".join(parts)


def parse_file_updates(answer_text: str) -> dict[str, str]:
    """Parse JSON file updates cleanly, stripping optional markdown fences."""
    cleaned = answer_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    data = json.loads(cleaned)
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict):
        raise ValueError("Expected top-level 'files' dict in JSON output.")
    return {str(k): str(v) for k, v in files.items()}


def verify_swe_patch(task: SWETask, updated_files: dict[str, str]) -> tuple[bool, int, str]:
    """Write repo + updated files + hidden tests to temp dir and execute pytest."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for rel, content in task.repo_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        for rel, content in updated_files.items():
            # Prevent path traversal outside temp workspace
            target = (root / rel).resolve()
            if root.resolve() not in target.parents and target != root.resolve():
                return False, -1, f"Unsafe path rejected: {rel}"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        for rel, content in task.hidden_tests.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, proc.returncode, out


def estimate_swe_cost(tasks: list[SWETask] | None = None, model: str = "subq-savant-1.4") -> float:
    ts = tasks or build_builtin_swe_tasks()
    total_in = sum(count_local_tokens(serialize_repo_prompt(t)) for t in ts)
    total_out = len(ts) * 2_500
    return estimate_cost_usd(total_in, total_out, model=model)


async def run_swe_suite(
    client: SubQClient,
    budget: BudgetTracker,
    results_dir: Path,
    *,
    reasoning_effort: str = "high",
) -> dict[str, Any]:
    """Run single-shot whole-repo SWE bugfix tasks and verify via pytest."""
    tasks = build_builtin_swe_tasks()
    results: list[SWEResult] = []

    for task in tasks:
        prompt = serialize_repo_prompt(task)
        est_in = count_local_tokens(prompt)
        budget.check_can_afford(est_in, 3_000, model=client.model)

        res = await client.chat_completion(
            [{"role": "user", "content": prompt}],
            stream=True,
            reasoning_effort=reasoning_effort,
            max_tokens=8_000,
        )
        entry = budget.record(
            suite="coding_swe",
            test_name=task.task_id,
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
            mod_files = list(updates.keys())
        except Exception as exc:
            passed, code, output, mod_files = False, -1, f"Patch parse/apply error: {exc}", []

        results.append(
            SWEResult(
                task_id=task.task_id,
                passed=passed,
                prompt_tokens=res.usage.prompt_tokens,
                completion_tokens=res.usage.completion_tokens,
                reasoning_tokens=res.usage.reasoning_tokens,
                modified_files=mod_files,
                pytest_exit_code=code,
                pytest_output=output[:1000],
                ttft_any_s=res.timing.ttft_any_s,
                total_s=res.timing.total_s,
                cost_usd=entry.cost_usd,
            )
        )

    pass_rate = sum(1 for r in results if r.passed) / max(1, len(results))
    summary = {
        "pass_rate": pass_rate,
        "passed": sum(1 for r in results if r.passed),
        "total": len(results),
        "reasoning_effort": reasoning_effort,
        "results": [asdict(r) for r in results],
    }
    out_path = results_dir / "coding_swe.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
