"""Parallel Best-of-N coding solver and verifier for a local chonk.cpp server.

Python 3.10+ stdlib only (no external packages). Works on Windows and Linux.

SECURITY NOTICE:
Code execution via --verify-tests runs model-generated Python code locally in a
subprocess with a timeout. It is NOT a security sandbox. Use --verify-tests only
with trusted local models inside a disposable, isolated environment.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


NON_SANDBOX_WARNING = (
    "WARNING: --verify-tests executes model-generated Python in a local subprocess "
    "(NOT a security sandbox). Use only with trusted models in a disposable environment."
)


@dataclass(frozen=True)
class Problem:
    name: str
    title: str
    prompt: str
    tests: str


BUILTIN_PROBLEMS: dict[str, Problem] = {
    "lru_cache": Problem(
        name="lru_cache",
        title="Least Recently Used (LRU) Cache",
        prompt=(
            "Write a self-contained Python 3.10+ implementation of `class LRUCache:`.\n"
            "Requirements:\n"
            "- `__init__(self, capacity: int)`: initialize cache with integer capacity.\n"
            "- `get(self, key: int) -> int`: return the value if present and mark key as most recently used; otherwise return -1.\n"
            "- `put(self, key: int, value: int) -> None`: insert or update key/value and mark as most recently used. "
            "If capacity is exceeded, evict the least recently used key. If capacity <= 0, do not store items.\n"
            "- Both `get` and `put` should run in O(1) average time (standard library imports like collections.OrderedDict are allowed).\n"
            "Return only Python code inside a single ```python code block with no extra commentary."
        ),
        tests=(
            "cache = LRUCache(2)\n"
            "assert cache.get(1) == -1\n"
            "cache.put(1, 10)\n"
            "cache.put(2, 20)\n"
            "assert cache.get(1) == 10\n"
            "cache.put(3, 30)\n"
            "assert cache.get(2) == -1\n"
            "assert cache.get(3) == 30\n"
            "cache.put(1, 100)\n"
            "cache.put(4, 40)\n"
            "assert cache.get(3) == -1\n"
            "assert cache.get(1) == 100\n"
            "assert cache.get(4) == 40\n"
            "c1 = LRUCache(1)\n"
            "c1.put(5, 50)\n"
            "c1.put(6, 60)\n"
            "assert c1.get(5) == -1 and c1.get(6) == 60\n"
            "c0 = LRUCache(0)\n"
            "c0.put(1, 1)\n"
            "assert c0.get(1) == -1\n"
            "big = LRUCache(5)\n"
            "for i in range(20):\n"
            "    big.put(i, i * 10)\n"
            "for i in range(15):\n"
            "    assert big.get(i) == -1\n"
            "for i in range(15, 20):\n"
            "    assert big.get(i) == i * 10\n"
        ),
    ),
    "interval_merge": Problem(
        name="interval_merge",
        title="Merge Overlapping Intervals",
        prompt=(
            "Write a self-contained Python 3.10+ function:\n"
            "`def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:`\n"
            "Requirements:\n"
            "- Merge all overlapping or touching closed integer intervals (where a[1] >= b[0]).\n"
            "- Input intervals may be unsorted, nested, negative, or empty.\n"
            "- Return a new list of merged intervals sorted ascending by start.\n"
            "- Do not mutate the caller's input list or inner interval lists.\n"
            "Return only Python code inside a single ```python code block with no extra commentary."
        ),
        tests=(
            "orig = [[8, 10], [1, 3], [2, 6], [15, 18]]\n"
            "snap = [row[:] for row in orig]\n"
            "assert merge_intervals(orig) == [[1, 6], [8, 10], [15, 18]]\n"
            "assert orig == snap\n"
            "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\n"
            "assert merge_intervals([[1, 10], [2, 3], [4, 8], [9, 10]]) == [[1, 10]]\n"
            "assert merge_intervals([[-5, -1], [-10, -4], [0, 0]]) == [[-10, -1], [0, 0]]\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[7, 9]]) == [[7, 9]]\n"
        ),
    ),
    "expr_eval": Problem(
        name="expr_eval",
        title="Integer Arithmetic Expression Evaluator",
        prompt=(
            "Write a self-contained Python 3.10+ function:\n"
            "`def eval_expr(expr: str) -> int:`\n"
            "Requirements:\n"
            "- Evaluate an arithmetic expression containing non-negative integer literals, "
            "operators `+`, `-`, `*`, `/`, unary `+`/`-`, parentheses `(` and `)`, and arbitrary whitespace.\n"
            "- Follow standard precedence (`*`, `/` before `+`, `-`; left-to-right associativity; parentheses override).\n"
            "- Integer division `/` must truncate toward zero (e.g., `-7 / 2 == -3`, `7 / -2 == -3`).\n"
            "- Do NOT call Python's `eval`, `exec`, or `compile`.\n"
            "Return only Python code inside a single ```python code block with no extra commentary."
        ),
        tests=(
            "import ast as _ast\n"
            "assert eval_expr('2 + 3 * 4') == 14\n"
            "assert eval_expr('(2 + 3) * 4') == 20\n"
            "assert eval_expr('((1 + 2) * (3 + 4)) - 5') == 16\n"
            "assert eval_expr('-3 + 5') == 2\n"
            "assert eval_expr('-(2 + 3) * 2') == -10\n"
            "assert eval_expr('-7 / 2') == -3\n"
            "assert eval_expr('7 / -2') == -3\n"
            "assert eval_expr('100 / 3 / 2') == 16\n"
            "assert eval_expr('  42  ') == 42\n"
            "assert eval_expr('10 - 3 - 2') == 5\n"
        ),
    ),
}


@dataclass
class CandidateResult:
    worker_id: int
    seed: int
    temperature: float
    request_s: float
    verify_s: float
    tokens: int
    tok_s: float
    status: str  # PASS, SYNTAX_OK, TEST_FAIL, SYNTAX_ERR, TIMEOUT, REQ_ERR, EMPTY
    note: str
    code: str


def normalize_chat_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid HTTP URL: {url}")
    base = url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def load_problem(problem_name: str, problem_file: Path | None) -> Problem:
    if problem_file is None:
        return BUILTIN_PROBLEMS[problem_name]
    raw = problem_file.read_text(encoding="utf-8")
    if problem_file.suffix.lower() == ".json":
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("prompt"), str):
            raise ValueError("JSON problem file must be an object with a string 'prompt' field.")
        return Problem(
            name=str(data.get("name") or problem_file.stem),
            title=str(data.get("title") or problem_file.stem),
            prompt=data["prompt"],
            tests=str(data.get("tests") or ""),
        )
    return Problem(
        name=problem_file.stem,
        title=problem_file.stem,
        prompt=raw.strip(),
        tests="",
    )


def extract_python_code(text: str) -> str:
    """Extract Python source from fenced markdown blocks or raw model text."""
    fenced = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return max(fenced, key=len).strip()
    return text.strip()


def check_syntax(code: str, problem_name: str) -> tuple[bool, str]:
    if not code.strip():
        return False, "empty output"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax error line {exc.lineno}: {exc.msg}"
    if problem_name == "expr_eval":
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"eval", "exec", "compile"}:
                    return False, f"disallowed call: {node.func.id}()"
    return True, "ast.parse ok"


def run_unit_tests(code: str, tests: str, timeout_s: float) -> tuple[str, str, float]:
    """Execute candidate code plus unit assertions in a separate Python subprocess."""
    t0 = time.perf_counter()
    if not tests.strip():
        return "SYNTAX_OK", "no tests provided", time.perf_counter() - t0
    harness = f"{code}\n\n# --- verification assertions ---\n{tests}\n"
    with tempfile.TemporaryDirectory(prefix="chonk_bon_") as tmpdir:
        script_path = Path(tmpdir) / "candidate.py"
        script_path.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(script_path)],
                cwd=tmpdir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return "TIMEOUT", f"exceeded {timeout_s:.1f}s timeout", time.perf_counter() - t0
    elapsed = time.perf_counter() - t0
    if proc.returncode == 0:
        return "PASS", "all assertions passed", elapsed
    err_lines = [line.strip() for line in (proc.stderr or proc.stdout).splitlines() if line.strip()]
    summary = err_lines[-1] if err_lines else f"exit code {proc.returncode}"
    return "TEST_FAIL", summary[:64], elapsed


def call_chat_completion(
    endpoint: str,
    model: str,
    prompt: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
) -> tuple[str, int]:
    """Send one OpenAI-compatible streaming chat completion request via stdlib urllib."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a precise Python 3.10+ coding assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": round(temperature, 4),
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        },
        method="POST",
    )
    chunks: list[str] = []
    tokens = 0
    saw_usage = False
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "application/json" in ctype:
            data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                chunks.append(msg.get("content") or "")
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
            text = "".join(chunks)
            if tokens == 0 and text:
                tokens = len(re.findall(r"\w+|[^\w\s]", text))
            return text, tokens

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    chunks.append(piece)
            usage = event.get("usage") or {}
            timings = event.get("timings") or {}
            if "completion_tokens" in usage and usage["completion_tokens"] is not None:
                tokens = int(usage["completion_tokens"])
                saw_usage = True
            elif not saw_usage and "predicted_n" in timings and timings["predicted_n"] is not None:
                tokens = int(timings["predicted_n"])

    text = "".join(chunks)
    if tokens == 0 and text:
        tokens = len(re.findall(r"\w+|[^\w\s]", text))
    return text, tokens


# --- Built-in CPU-only Mock Server (realistic mix of passing & buggy candidates) ---

MOCK_SOLUTIONS: dict[str, list[tuple[str, float]]] = {
    "lru_cache": [
        # 0: subtle bug - forgets to refresh key recency on get()
        (
            "```python\n"
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.cap = capacity\n"
            "        self.data = OrderedDict()\n"
            "    def get(self, key: int) -> int:\n"
            "        return self.data.get(key, -1)\n"
            "    def put(self, key: int, value: int) -> None:\n"
            "        if self.cap <= 0:\n"
            "            return\n"
            "        self.data[key] = value\n"
            "        if len(self.data) > self.cap:\n"
            "            self.data.popitem(last=False)\n"
            "```",
            0.009,
        ),
        # 1: clean passing solution (fast)
        (
            "```python\n"
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self.cache: OrderedDict[int, int] = OrderedDict()\n\n"
            "    def get(self, key: int) -> int:\n"
            "        if key not in self.cache:\n"
            "            return -1\n"
            "        self.cache.move_to_end(key)\n"
            "        return self.cache[key]\n\n"
            "    def put(self, key: int, value: int) -> None:\n"
            "        if self.capacity <= 0:\n"
            "            return\n"
            "        if key in self.cache:\n"
            "            self.cache.move_to_end(key)\n"
            "        self.cache[key] = value\n"
            "        if len(self.cache) > self.capacity:\n"
            "            self.cache.popitem(last=False)\n"
            "```",
            0.005,
        ),
        # 2: syntax error
        (
            "```python\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int)\n"
            "        self.capacity = capacity\n"
            "```",
            0.006,
        ),
        # 3: clean passing solution (slower)
        (
            "```python\n"
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self._cap = max(0, capacity)\n"
            "        self._store = OrderedDict()\n\n"
            "    def get(self, key: int) -> int:\n"
            "        val = self._store.get(key)\n"
            "        if val is None:\n"
            "            return -1\n"
            "        self._store.move_to_end(key)\n"
            "        return val\n\n"
            "    def put(self, key: int, value: int) -> None:\n"
            "        if self._cap == 0:\n"
            "            return\n"
            "        self._store[key] = value\n"
            "        self._store.move_to_end(key)\n"
            "        while len(self._store) > self._cap:\n"
            "            self._store.popitem(last=False)\n"
            "```",
            0.011,
        ),
        # 4: subtle bug - evicts MRU instead of LRU
        (
            "```python\n"
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.cap = capacity\n"
            "        self.od = OrderedDict()\n"
            "    def get(self, key: int) -> int:\n"
            "        if key not in self.od:\n"
            "            return -1\n"
            "        self.od.move_to_end(key)\n"
            "        return self.od[key]\n"
            "    def put(self, key: int, value: int) -> None:\n"
            "        if self.cap <= 0:\n"
            "            return\n"
            "        self.od[key] = value\n"
            "        self.od.move_to_end(key)\n"
            "        if len(self.od) > self.cap:\n"
            "            self.od.popitem(last=True)\n"
            "```",
            0.008,
        ),
    ],
    "interval_merge": [
        # 0: subtle bug - uses < instead of <= (fails touching intervals)
        (
            "```python\n"
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted((a, b) for a, b in intervals)\n"
            "    out = [[ordered[0][0], ordered[0][1]]]\n"
            "    for start, end in ordered[1:]:\n"
            "        if start < out[-1][1]:\n"
            "            out[-1][1] = max(out[-1][1], end)\n"
            "        else:\n"
            "            out.append([start, end])\n"
            "    return out\n"
            "```",
            0.008,
        ),
        # 1: clean passing solution (fast)
        (
            "```python\n"
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted([iv[0], iv[1]] for iv in intervals)\n"
            "    merged = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        if start <= merged[-1][1]:\n"
            "            if end > merged[-1][1]:\n"
            "                merged[-1][1] = end\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    return merged\n"
            "```",
            0.005,
        ),
        # 2: syntax error
        (
            "```python\n"
            "def merge_intervals(intervals):\n"
            "    return [x for x in intervals if\n"
            "```",
            0.006,
        ),
        # 3: clean passing solution (slower)
        (
            "```python\n"
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    result: list[list[int]] = []\n"
            "    for start, end in sorted((x[0], x[1]) for x in intervals):\n"
            "        if not result or start > result[-1][1]:\n"
            "            result.append([start, end])\n"
            "        else:\n"
            "            result[-1][1] = max(result[-1][1], end)\n"
            "    return result\n"
            "```",
            0.011,
        ),
        # 4: subtle bug - mutates input list in place
        (
            "```python\n"
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    intervals.sort()\n"
            "    out = []\n"
            "    for iv in intervals:\n"
            "        if not out or iv[0] > out[-1][1]:\n"
            "            out.append(iv)\n"
            "        else:\n"
            "            out[-1][1] = max(out[-1][1], iv[1])\n"
            "    return out\n"
            "```",
            0.007,
        ),
    ],
    "expr_eval": [
        # 0: subtle bug - uses // floor division instead of truncation toward zero
        (
            "```python\n"
            "def eval_expr(expr: str) -> int:\n"
            "    tokens = []\n"
            "    i = 0\n"
            "    while i < len(expr):\n"
            "        ch = expr[i]\n"
            "        if ch.isspace():\n"
            "            i += 1\n"
            "        elif ch.isdigit():\n"
            "            j = i\n"
            "            while j < len(expr) and expr[j].isdigit():\n"
            "                j += 1\n"
            "            tokens.append(expr[i:j])\n"
            "            i = j\n"
            "        else:\n"
            "            tokens.append(ch)\n"
            "            i += 1\n"
            "    pos = 0\n"
            "    def parse_expr():\n"
            "        nonlocal pos\n"
            "        val = parse_term()\n"
            "        while pos < len(tokens) and tokens[pos] in ('+', '-'):\n"
            "            op = tokens[pos]; pos += 1\n"
            "            rhs = parse_term()\n"
            "            val = val + rhs if op == '+' else val - rhs\n"
            "        return val\n"
            "    def parse_term():\n"
            "        nonlocal pos\n"
            "        val = parse_factor()\n"
            "        while pos < len(tokens) and tokens[pos] in ('*', '/'):\n"
            "            op = tokens[pos]; pos += 1\n"
            "            rhs = parse_factor()\n"
            "            val = val * rhs if op == '*' else val // rhs\n"
            "        return val\n"
            "    def parse_factor():\n"
            "        nonlocal pos\n"
            "        tok = tokens[pos]\n"
            "        if tok == '+': pos += 1; return parse_factor()\n"
            "        if tok == '-': pos += 1; return -parse_factor()\n"
            "        if tok == '(':\n"
            "            pos += 1; val = parse_expr(); pos += 1; return val\n"
            "        pos += 1; return int(tok)\n"
            "    return parse_expr()\n"
            "```",
            0.008,
        ),
        # 1: clean passing solution (fast)
        (
            "```python\n"
            "def eval_expr(expr: str) -> int:\n"
            "    tokens: list[str] = []\n"
            "    i, n = 0, len(expr)\n"
            "    while i < n:\n"
            "        ch = expr[i]\n"
            "        if ch.isspace():\n"
            "            i += 1\n"
            "        elif ch.isdigit():\n"
            "            j = i\n"
            "            while j < n and expr[j].isdigit():\n"
            "                j += 1\n"
            "            tokens.append(expr[i:j])\n"
            "            i = j\n"
            "        else:\n"
            "            tokens.append(ch)\n"
            "            i += 1\n"
            "    idx = 0\n"
            "    def parse_add() -> int:\n"
            "        nonlocal idx\n"
            "        val = parse_mul()\n"
            "        while idx < len(tokens) and tokens[idx] in ('+', '-'):\n"
            "            op = tokens[idx]\n"
            "            idx += 1\n"
            "            rhs = parse_mul()\n"
            "            val = val + rhs if op == '+' else val - rhs\n"
            "        return val\n"
            "    def parse_mul() -> int:\n"
            "        nonlocal idx\n"
            "        val = parse_unary()\n"
            "        while idx < len(tokens) and tokens[idx] in ('*', '/'):\n"
            "            op = tokens[idx]\n"
            "            idx += 1\n"
            "            rhs = parse_unary()\n"
            "            val = val * rhs if op == '*' else int(val / rhs)\n"
            "        return val\n"
            "    def parse_unary() -> int:\n"
            "        nonlocal idx\n"
            "        tok = tokens[idx]\n"
            "        if tok == '+':\n"
            "            idx += 1\n"
            "            return parse_unary()\n"
            "        if tok == '-':\n"
            "            idx += 1\n"
            "            return -parse_unary()\n"
            "        if tok == '(':\n"
            "            idx += 1\n"
            "            val = parse_add()\n"
            "            idx += 1\n"
            "            return val\n"
            "        idx += 1\n"
            "        return int(tok)\n"
            "    return parse_add()\n"
            "```",
            0.005,
        ),
        # 2: syntax error
        (
            "```python\n"
            "def eval_expr(expr: str) -> int:\n"
            "    return (1 +\n"
            "```",
            0.006,
        ),
        # 3: clean passing solution (slower)
        (
            "```python\n"
            "import re\n\n"
            "def eval_expr(expr: str) -> int:\n"
            "    tokens = re.findall(r'\\d+|[()+\\-*/]', expr)\n"
            "    pos = 0\n"
            "    def parse_sum() -> int:\n"
            "        nonlocal pos\n"
            "        left = parse_prod()\n"
            "        while pos < len(tokens) and tokens[pos] in ('+', '-'):\n"
            "            op = tokens[pos]; pos += 1\n"
            "            right = parse_prod()\n"
            "            left = left + right if op == '+' else left - right\n"
            "        return left\n"
            "    def parse_prod() -> int:\n"
            "        nonlocal pos\n"
            "        left = parse_atom()\n"
            "        while pos < len(tokens) and tokens[pos] in ('*', '/'):\n"
            "            op = tokens[pos]; pos += 1\n"
            "            right = parse_atom()\n"
            "            left = left * right if op == '*' else int(left / right)\n"
            "        return left\n"
            "    def parse_atom() -> int:\n"
            "        nonlocal pos\n"
            "        tok = tokens[pos]\n"
            "        if tok == '+':\n"
            "            pos += 1\n"
            "            return parse_atom()\n"
            "        if tok == '-':\n"
            "            pos += 1\n"
            "            return -parse_atom()\n"
            "        if tok == '(':\n"
            "            pos += 1\n"
            "            val = parse_sum()\n"
            "            pos += 1\n"
            "            return val\n"
            "        pos += 1\n"
            "        return int(tok)\n"
            "    return parse_sum()\n"
            "```",
            0.010,
        ),
        # 4: disallowed eval() call
        (
            "```python\n"
            "def eval_expr(expr: str) -> int:\n"
            "    return int(eval(expr))\n"
            "```",
            0.007,
        ),
    ],
}


def _detect_mock_problem(prompt: str) -> str:
    if "class LRUCache" in prompt:
        return "lru_cache"
    if "def merge_intervals" in prompt:
        return "interval_merge"
    if "def eval_expr" in prompt:
        return "expr_eval"
    return "custom"


class _MockServer(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True
    allow_reuse_address = True


class _MockHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        messages = req.get("messages") or []
        prompt = messages[-1].get("content", "") if messages else ""
        seed = int(req.get("seed", 0))
        prob_key = _detect_mock_problem(prompt)

        if prob_key in MOCK_SOLUTIONS:
            pool = MOCK_SOLUTIONS[prob_key]
            code_text, step_delay = pool[seed % len(pool)]
        else:
            # Generic custom problem fallback: mix of valid Python and 1 syntax error
            if seed % 4 == 2:
                code_text = "```python\ndef solve(x):\n    return (\n```"
                step_delay = 0.006
            else:
                fn_match = re.search(r"def\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)", prompt)
                fn_name = fn_match.group(1) if fn_match else "solve"
                fn_args = fn_match.group(2) if fn_match else "x"
                first_arg = fn_args.split(",")[0].split(":")[0].strip() or "x"
                code_text = (
                    f"```python\ndef {fn_name}({fn_args}):\n"
                    f"    return {first_arg} * 2\n```"
                )
                step_delay = 0.005 if seed % 2 == 1 else 0.010

        lines = code_text.splitlines(keepends=True)
        chunks = [line for line in lines if line]
        token_count = max(len(re.findall(r"\w+|[^\w\s]", code_text)), len(chunks))

        if not req.get("stream", False):
            time.sleep(step_delay * max(len(chunks), 8))
            body = json.dumps(
                {
                    "id": f"mock-bon-{seed}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": code_text}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": token_count},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        emitted = 0
        per_chunk = max(1, token_count // max(1, len(chunks)))
        for idx, chunk in enumerate(chunks):
            emitted = min(token_count, emitted + per_chunk) if idx < len(chunks) - 1 else token_count
            event = {
                "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                "timings": {"predicted_n": emitted},
            }
            self.wfile.write(b"data: " + json.dumps(event).encode("utf-8") + b"\n\n")
            self.wfile.flush()
            time.sleep(step_delay)
        final_event = {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": token_count},
        }
        self.wfile.write(b"data: " + json.dumps(final_event).encode("utf-8") + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@contextlib.contextmanager
def mock_server():
    server = _MockServer(("127.0.0.1", 0), _MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def compute_temperatures(n: int, temp_min: float, temp_max: float) -> list[float]:
    if n <= 1:
        return [temp_min]
    step = (temp_max - temp_min) / (n - 1)
    return [round(temp_min + i * step, 4) for i in range(n)]


def run_best_of_n(
    endpoint: str,
    model: str,
    problem: Problem,
    num_candidates: int,
    concurrency: int,
    base_seed: int,
    temp_min: float,
    temp_max: float,
    max_tokens: int,
    request_timeout: float,
    verify_tests: bool,
    test_timeout: float,
) -> dict[str, Any]:
    temps = compute_temperatures(num_candidates, temp_min, temp_max)
    raw_results: list[tuple[int, int, float, float, int, str, str | None]] = []

    def generate_one(idx: int) -> tuple[int, int, float, float, int, str, str | None]:
        seed = base_seed + idx
        temp = temps[idx]
        t_req = time.perf_counter()
        try:
            raw_text, tokens = call_chat_completion(
                endpoint=endpoint,
                model=model,
                prompt=problem.prompt,
                seed=seed,
                temperature=temp,
                max_tokens=max_tokens,
                timeout_s=request_timeout,
            )
            req_s = time.perf_counter() - t_req
            return idx, seed, temp, req_s, tokens, raw_text, None
        except (OSError, urllib.error.URLError, ValueError, RuntimeError) as exc:
            req_s = time.perf_counter() - t_req
            return idx, seed, temp, req_s, 0, "", str(exc)[:64]

    def verify_one(item: tuple[int, int, float, float, int, str, str | None]) -> CandidateResult:
        idx, seed, temp, req_s, tokens, raw_text, err = item
        if err is not None:
            return CandidateResult(
                worker_id=idx + 1,
                seed=seed,
                temperature=temp,
                request_s=req_s,
                verify_s=0.0,
                tokens=0,
                tok_s=0.0,
                status="REQ_ERR",
                note=err,
                code="",
            )

        tok_s = tokens / req_s if req_s > 0 else 0.0
        code = extract_python_code(raw_text)
        if not code:
            return CandidateResult(
                worker_id=idx + 1,
                seed=seed,
                temperature=temp,
                request_s=req_s,
                verify_s=0.0,
                tokens=tokens,
                tok_s=tok_s,
                status="EMPTY",
                note="no code returned",
                code="",
            )

        ok_syntax, note = check_syntax(code, problem.name)
        if not ok_syntax:
            return CandidateResult(
                worker_id=idx + 1,
                seed=seed,
                temperature=temp,
                request_s=req_s,
                verify_s=0.0,
                tokens=tokens,
                tok_s=tok_s,
                status="SYNTAX_ERR",
                note=note[:64],
                code=code,
            )

        if not verify_tests:
            return CandidateResult(
                worker_id=idx + 1,
                seed=seed,
                temperature=temp,
                request_s=req_s,
                verify_s=0.0,
                tokens=tokens,
                tok_s=tok_s,
                status="SYNTAX_OK",
                note="syntax ok (tests skipped)",
                code=code,
            )

        status, vnote, verify_s = run_unit_tests(code, problem.tests, timeout_s=test_timeout)
        return CandidateResult(
            worker_id=idx + 1,
            seed=seed,
            temperature=temp,
            request_s=req_s,
            verify_s=verify_s,
            tokens=tokens,
            tok_s=tok_s,
            status=status,
            note=vnote,
            code=code,
        )

    total_start = time.perf_counter()
    worker_count = max(1, min(concurrency, num_candidates))
    gen_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        gen_futs = [pool.submit(generate_one, i) for i in range(num_candidates)]
        for fut in as_completed(gen_futs):
            raw_results.append(fut.result())
    gen_wall_s = time.perf_counter() - gen_start

    results: list[CandidateResult] = []
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        ver_futs = [pool.submit(verify_one, item) for item in raw_results]
        for fut in as_completed(ver_futs):
            results.append(fut.result())
    total_wall_s = time.perf_counter() - total_start
    results.sort(key=lambda r: r.worker_id)

    sum_request_s = sum(r.request_s for r in results)
    total_tokens = sum(r.tokens for r in results)
    agg_tok_s = total_tokens / gen_wall_s if gen_wall_s > 0 else 0.0
    speedup = sum_request_s / gen_wall_s if gen_wall_s > 0 else 0.0

    passing = [r for r in results if r.status == "PASS"]
    syntax_valid_all = [r for r in results if r.status in ("PASS", "SYNTAX_OK", "TEST_FAIL", "TIMEOUT")]
    syntax_untested = [r for r in results if r.status in ("PASS", "SYNTAX_OK")]
    if verify_tests and problem.tests.strip():
        eligible = passing
    else:
        eligible = syntax_untested
    winner = min(eligible, key=lambda r: (r.request_s, r.worker_id)) if eligible else None

    return {
        "problem": problem.name,
        "title": problem.title,
        "num_candidates": num_candidates,
        "concurrency": concurrency,
        "verify_tests": verify_tests,
        "wall_s": round(gen_wall_s, 4),
        "total_wall_s": round(total_wall_s, 4),
        "sum_request_s": round(sum_request_s, 4),
        "speedup": round(speedup, 2),
        "total_tokens": total_tokens,
        "agg_tok_s": round(agg_tok_s, 2),
        "passed": len(passing),
        "syntax_ok": len(syntax_valid_all),
        "winner_worker": winner.worker_id if winner else None,
        "winner_request_s": round(winner.request_s, 4) if winner else None,
        "winner_code": winner.code if winner else "",
        "results": [asdict(r) for r in results],
    }


def format_summary(report: dict[str, Any], mode_label: str, endpoint: str, out_file: Path | None) -> str:
    lines: list[str] = []
    lines.append("=" * 94)
    lines.append(
        f"chonk.cpp Best-of-N Solver | {mode_label} | Problem: {report['problem']} ({report['title']})"
    )
    lines.append(f"Endpoint: {endpoint} | Candidates: {report['num_candidates']} | Concurrency: {report['concurrency']}")
    lines.append("=" * 94)
    lines.append(
        f"{'Worker':<7} {'Seed':<6} {'Temp':<6} {'Tokens':>7} {'Req(s)':>8} {'Tok/s':>8}  {'Status':<11} {'Note'}"
    )
    lines.append("-" * 94)
    win_id = report["winner_worker"]
    for row in report["results"]:
        mark = "*" if win_id is not None and row["worker_id"] == win_id else " "
        lines.append(
            f"{mark}#{row['worker_id']:<5} {row['seed']:<6} {row['temperature']:<6.2f} "
            f"{row['tokens']:>7} {row['request_s']:>8.3f} {row['tok_s']:>8.1f}  "
            f"{row['status']:<11} {row['note']}"
        )
    lines.append("-" * 94)
    n = report["num_candidates"]
    if report["verify_tests"]:
        lines.append(f"Passed: {report['passed']} / {n}   (Syntax OK: {report['syntax_ok']} / {n})")
    else:
        lines.append(f"Syntax OK: {report['syntax_ok']} / {n}   (Unit tests skipped; pass --verify-tests to run)")
    lines.append(
        f"Wall clock: {report['wall_s']:.3f}s | Serial sum: {report['sum_request_s']:.3f}s | "
        f"Parallel speedup: {report['speedup']:.2f}x | Aggregate output: {report['agg_tok_s']:.1f} tok/s "
        f"({report['total_tokens']} tokens)"
    )
    if win_id is not None:
        label = "Fastest passing candidate" if report["verify_tests"] else "Fastest syntax-valid candidate"
        lines.append(f"{label}: Worker #{win_id} ({report['winner_request_s']:.3f}s)")
        if out_file is not None:
            lines.append(f"Saved winner to: {out_file}")
    else:
        lines.append("Winner: NONE (no candidate succeeded)")
    lines.append("=" * 94)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Best-of-N parallel coding generation and optional unit verification against "
            "a local chonk.cpp server (-np 8). " + NON_SANDBOX_WARNING
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="OpenAI-compatible server base URL.")
    parser.add_argument("--model", default="local-model", help="Model identifier sent in API payload.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Maximum concurrent in-flight requests (default: 8).",
    )
    parser.add_argument(
        "--n",
        "--candidates",
        dest="num_candidates",
        type=int,
        default=None,
        help="Total candidate solutions to generate (default: matches --concurrency).",
    )
    parser.add_argument(
        "--problem",
        choices=sorted(BUILTIN_PROBLEMS.keys()),
        default="lru_cache",
        help="Built-in algorithmic benchmark problem (default: lru_cache).",
    )
    parser.add_argument(
        "--problem-file",
        type=Path,
        default=None,
        help="Path to a custom problem (.txt/.md prompt or .json with 'prompt' and optional 'tests').",
    )
    parser.add_argument("--base-seed", type=int, default=42, help="Base seed; worker i uses base_seed + i.")
    parser.add_argument("--temp-min", type=float, default=0.1, help="Minimum sampling temperature (default: 0.1).")
    parser.add_argument("--temp-max", type=float, default=0.8, help="Maximum sampling temperature (default: 0.8).")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per candidate (default: 512).")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds (default: 120).")
    parser.add_argument(
        "--verify-tests",
        action="store_true",
        help=(
            "Execute built-in or problem-file unit assertions in a subprocess with strict timeout. "
            "NOT A SECURITY SANDBOX: executes model-generated Python locally."
        ),
    )
    parser.add_argument(
        "--test-timeout",
        type=float,
        default=5.0,
        help="Per-candidate unit test subprocess timeout in seconds (default: 5.0).",
    )
    parser.add_argument("--out-file", type=Path, default=None, help="Write winning Python solution to this path.")
    parser.add_argument("--json-out", type=Path, default=None, help="Write full run metrics JSON to this path.")
    parser.add_argument(
        "--mock-server",
        action="store_true",
        help="Start a built-in CPU-only loopback mock HTTP server for zero-GPU dry runs and CI.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    num_candidates = args.num_candidates if args.num_candidates is not None else args.concurrency
    if num_candidates < 1:
        parser.error("--n must be >= 1")
    if args.max_tokens < 1 or args.timeout <= 0 or args.test_timeout <= 0:
        parser.error("--max-tokens, --timeout, and --test-timeout must be positive")

    try:
        problem = load_problem(args.problem, args.problem_file)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error loading problem: {exc}", file=sys.stderr)
        return 2

    if args.verify_tests:
        print(NON_SANDBOX_WARNING, flush=True)

    ctx = mock_server() if args.mock_server else contextlib.nullcontext(args.url)
    with ctx as base_url:
        try:
            endpoint = normalize_chat_url(base_url)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        mode_label = "CPU MOCK" if args.mock_server else "LIVE SERVER"
        report = run_best_of_n(
            endpoint=endpoint,
            model=args.model,
            problem=problem,
            num_candidates=num_candidates,
            concurrency=args.concurrency,
            base_seed=args.base_seed,
            temp_min=args.temp_min,
            temp_max=args.temp_max,
            max_tokens=args.max_tokens,
            request_timeout=args.timeout,
            verify_tests=args.verify_tests,
            test_timeout=args.test_timeout,
        )

    if args.out_file is not None and report["winner_code"]:
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(report["winner_code"].rstrip() + "\n", encoding="utf-8")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(format_summary(report, mode_label, endpoint, args.out_file if report["winner_code"] else None))
    return 0 if report["winner_worker"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
