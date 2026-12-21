# chonk.cpp Real-World Multi-Agent Workflows

Three zero-dependency Python 3.10+ workflow demos showing how one local `chonk.cpp` server (`-np 8` or higher) drives parallel multi-agent coding, verification, and offline code review on Windows and Linux.

- **Zero external Python dependencies** (Python 3.10+ standard library only)
- **100% local & offline** (no cloud API keys, no source code leaves your machine)
- **Built-in `--mock-server`** in every workflow for instant CPU-only dry runs and CI testing

---

## 1. Launch One Local `chonk.cpp` Server

Start a single local server with parallel slots (`-np 8` for 8 concurrent workers; raise to `-np 16` or `-np 32` for wider swarms):

```bash
chonk -m /path/to/your-model.gguf -np 8 --host 127.0.0.1 --port 8080
```

Wait until the server prints that it is listening on `http://127.0.0.1:8080`, then run any of the three demos below in a second terminal.

---

## 2. Demo A: Parallel Developer Toolkit Builder (`chonk_swarm_demo.py`)

Fans out concurrent chat completion streams to generate, compile, and verify a multi-tool Python CLI package in one shot.

**Live local server (`-np 8` / `-np 16` / `-np 32`):**

```bash
python chonk_swarm_demo.py --url http://127.0.0.1:8080 --model local-model --agents 8 --out-dir toolkit_out
```

**Zero-GPU CPU dry run (`--mock-server`):**

```bash
python chonk_swarm_demo.py --mock-server --agents 8 --out-dir toolkit_mock
```

---

## 3. Demo B: Parallel Best-of-N Coding Solver & Verifier (`chonk_best_of_n.py`)

Sends `N` (default `8`) concurrent candidate requests with varied seeds and temperatures for a self-contained coding benchmark (`lru_cache`, `interval_merge`, `expr_eval`, or a custom `--problem-file`), checks Python syntax via `ast.parse`, optionally verifies unit assertions, selects the fastest passing candidate, and reports exact parallel wall-clock vs serial speedup.

> **Security Note:** Passing `--verify-tests` executes model-generated Python code locally in a subprocess with a strict timeout (default `5s`). It is **not** a security sandbox. Use `--verify-tests` only with trusted local models in a disposable environment.

**Live local server (`-np 8`):**

```bash
# Syntax check only (does not execute generated code)
python chonk_best_of_n.py --url http://127.0.0.1:8080 --model local-model --concurrency 8 --problem lru_cache

# With unit test verification + save winning implementation
python chonk_best_of_n.py --url http://127.0.0.1:8080 --model local-model --concurrency 8 --problem expr_eval --verify-tests --out-file winner_expr_eval.py

# Custom problem file (.txt/.md prompt or .json with "prompt" and optional "tests")
python chonk_best_of_n.py --url http://127.0.0.1:8080 --model local-model --concurrency 8 --problem-file my_problem.json --verify-tests --out-file winner.py
```

**Zero-GPU CPU dry run (`--mock-server`):**

```bash
python chonk_best_of_n.py --mock-server --concurrency 8 --problem lru_cache --verify-tests --out-file winner_lru.py
```

---

## 4. Demo C: 100%-Offline Multi-File Code & PR Reviewer (`chonk_pr_audit_swarm.py`)

Scans a directory (`--dir`) or splits a `git diff` per file (`--git-diff`), fans out up to `--concurrency 8` (or `16`) concurrent review requests to one local `chonk.cpp` server, groups findings by severity (`HIGH`, `MEDIUM`, `LOW`, `INFO`), prints a terminal summary table, and optionally writes a Markdown report (`--report-md`).

**Live local server (`-np 8`):**

```bash
# Audit up to 16 source files in a local directory
python chonk_pr_audit_swarm.py --url http://127.0.0.1:8080 --model local-model --dir ./src --concurrency 8 --max-files 16 --max-bytes 12000 --report-md audit_report.md

# Audit every changed file in a git diff (e.g. HEAD, main, HEAD~1..HEAD, or staged)
python chonk_pr_audit_swarm.py --url http://127.0.0.1:8080 --model local-model --git-diff HEAD --concurrency 8 --report-md pr_review.md
```

**Zero-GPU CPU dry run (`--mock-server`):**

```bash
python chonk_pr_audit_swarm.py --mock-server --dir . --concurrency 8 --max-files 8 --report-md mock_audit.md
```

---

## 5. Run the Offline CPU Test Suite

Verify both workflow scripts end-to-end against their built-in loopback mock servers (no GPU required):

```bash
python -m pytest -v tests/test_swarm_workflows.py
```
