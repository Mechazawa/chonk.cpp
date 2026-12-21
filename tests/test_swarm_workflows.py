"""Offline CPU-only pytest suite for chonk_best_of_n.py and chonk_pr_audit_swarm.py.

Run with:
    python -m pytest -v test_swarm_workflows.py
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(ROOT))

import chonk_best_of_n as bon  # noqa: E402
import chonk_pr_audit_swarm as audit  # noqa: E402

BEST_OF_N_SCRIPT = ROOT / "chonk_best_of_n.py"
PR_AUDIT_SCRIPT = ROOT / "chonk_pr_audit_swarm.py"
README_FILE = ROOT / "README.md"

BANNED_DASHES = ("\u2013", "\u2014")
PRIVATE_PATH_RE = re.compile(r"(?i)(?:[a-z]:\\Users\\|/(?:home|Users)/)")


def run_cli(script: Path, args: list[str], cwd: Path, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(script), *args],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def assert_clean_text(text: str, label: str = "text") -> None:
    for ch in BANNED_DASHES:
        assert ch not in text, f"Found banned dash U+{ord(ch):04X} in {label}"


# ---------------------------------------------------------------------------
# Deliverable 1: chonk_best_of_n.py tests
# ---------------------------------------------------------------------------


def test_best_of_n_help_and_non_sandbox_warning(tmp_path: Path) -> None:
    proc = run_cli(BEST_OF_N_SCRIPT, ["--help"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--url", "--model", "--concurrency", "--mock-server", "--problem", "--problem-file", "--verify-tests", "--out-file"):
        assert flag in proc.stdout
    assert "NOT a security sandbox" in proc.stdout or "NOT A SECURITY SANDBOX" in proc.stdout
    assert_clean_text(proc.stdout, "best_of_n --help")


@pytest.mark.parametrize("problem_name", ["lru_cache", "interval_merge", "expr_eval"])
def test_best_of_n_mock_e2e_all_builtins(tmp_path: Path, problem_name: str) -> None:
    out_file = tmp_path / f"winner_{problem_name}.py"
    json_out = tmp_path / f"metrics_{problem_name}.json"

    proc = run_cli(
        BEST_OF_N_SCRIPT,
        [
            "--mock-server",
            "--problem",
            problem_name,
            "--concurrency",
            "8",
            "--verify-tests",
            "--out-file",
            str(out_file),
            "--json-out",
            str(json_out),
        ],
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "NOT a security sandbox" in proc.stdout
    assert "Parallel speedup:" in proc.stdout
    assert "Aggregate output:" in proc.stdout
    assert "Fastest passing candidate:" in proc.stdout
    assert_clean_text(proc.stdout, f"best_of_n {problem_name} stdout")

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["num_candidates"] == 8
    assert data["concurrency"] == 8
    # Mix of passing and failing/syntax-error candidates must both be verified
    assert 1 <= data["passed"] < data["syntax_ok"] < 8
    statuses = {row["status"] for row in data["results"]}
    assert "PASS" in statuses
    assert "SYNTAX_ERR" in statuses
    assert "TEST_FAIL" in statuses
    # Real loopback HTTP concurrency
    assert data["sum_request_s"] > data["wall_s"]
    assert data["speedup"] > 1.2
    assert data["agg_tok_s"] > 0

    # Winner must match fastest passing candidate
    passing_rows = [r for r in data["results"] if r["status"] == "PASS"]
    fastest = min(passing_rows, key=lambda r: (r["request_s"], r["worker_id"]))
    assert data["winner_worker"] == fastest["worker_id"]

    # Saved winning file must parse and pass built-in unit assertions cleanly
    assert out_file.exists()
    winner_code = out_file.read_text(encoding="utf-8")
    ast.parse(winner_code)
    status, note, _ = bon.run_unit_tests(winner_code, bon.BUILTIN_PROBLEMS[problem_name].tests, timeout_s=5.0)
    assert status == "PASS", note


def test_best_of_n_syntax_only_without_verify_flag(tmp_path: Path) -> None:
    out_file = tmp_path / "syntax_winner.py"
    json_out = tmp_path / "syntax_only.json"
    proc = run_cli(
        BEST_OF_N_SCRIPT,
        [
            "--mock-server",
            "--problem",
            "lru_cache",
            "--concurrency",
            "4",
            "--out-file",
            str(out_file),
            "--json-out",
            str(json_out),
        ],
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Unit tests skipped" in proc.stdout
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["verify_tests"] is False
    assert data["passed"] == 0
    assert data["syntax_ok"] >= 1
    assert all(r["verify_s"] == 0.0 for r in data["results"])
    assert out_file.exists()


def test_best_of_n_custom_problem_file_json_and_txt(tmp_path: Path) -> None:
    # JSON problem file with custom tests
    prob_json = tmp_path / "double_num.json"
    prob_json.write_text(
        json.dumps(
            {
                "name": "double_num",
                "title": "Double Integer",
                "prompt": "Write `def double_val(n: int) -> int:` returning n * 2.",
                "tests": "assert double_val(3) == 6\nassert double_val(-4) == -8\n",
            }
        ),
        encoding="utf-8",
    )
    out_py = tmp_path / "double_winner.py"
    proc = run_cli(
        BEST_OF_N_SCRIPT,
        [
            "--mock-server",
            "--problem-file",
            str(prob_json),
            "--concurrency",
            "4",
            "--verify-tests",
            "--out-file",
            str(out_py),
        ],
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out_py.exists()
    assert "def double_val" in out_py.read_text(encoding="utf-8")

    # Plain text problem file (no tests)
    prob_txt = tmp_path / "plain_problem.txt"
    prob_txt.write_text("Write `def scale(v: int) -> int:` that doubles v.\n", encoding="utf-8")
    proc2 = run_cli(
        BEST_OF_N_SCRIPT,
        ["--mock-server", "--problem-file", str(prob_txt), "--concurrency", "4"],
        cwd=tmp_path,
    )
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    assert "Syntax OK:" in proc2.stdout


def test_best_of_n_explicit_loopback_url_and_timeout_guard(tmp_path: Path) -> None:
    with bon.mock_server() as url:
        proc = run_cli(
            BEST_OF_N_SCRIPT,
            ["--url", url, "--problem", "interval_merge", "--concurrency", "4", "--verify-tests"],
            cwd=tmp_path,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "LIVE SERVER" in proc.stdout

    # Subprocess timeout enforcement unit check
    status, note, elapsed = bon.run_unit_tests(
        "def hang():\n    while True:\n        pass\n",
        "hang()\n",
        timeout_s=0.4,
    )
    assert status == "TIMEOUT"
    assert "timeout" in note.lower()
    assert elapsed < 3.0


# ---------------------------------------------------------------------------
# Deliverable 2: chonk_pr_audit_swarm.py tests
# ---------------------------------------------------------------------------


def test_pr_audit_help(tmp_path: Path) -> None:
    proc = run_cli(PR_AUDIT_SCRIPT, ["--help"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    for flag in ("--dir", "--git-diff", "--url", "--model", "--concurrency", "--max-files", "--max-bytes", "--report-md", "--mock-server"):
        assert flag in proc.stdout
    assert_clean_text(proc.stdout, "pr_audit --help")


def test_pr_audit_dir_scan_mock_e2e(tmp_path: Path) -> None:
    sample_dir = tmp_path / "sample_repo"
    sample_dir.mkdir()
    (sample_dir / "app.py").write_text(
        "import subprocess\n\ndef run_cmd(cmd):\n    return subprocess.run(cmd, shell=True)\n",
        encoding="utf-8",
    )
    (sample_dir / "calc.py").write_text(
        "def bad_eval(s):\n    try:\n        return eval(s)\n    except:\n        return None\n",
        encoding="utf-8",
    )
    (sample_dir / "kernel.cu").write_text(
        "void copy_buf(void* dst, void* src, size_t n) {\n    // TODO check return value\n    cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice);\n}\n",
        encoding="utf-8",
    )
    (sample_dir / "legacy.cpp").write_text(
        "#include <cstring>\nvoid f(char* out, const char* in) { strcpy(out, in); }\n",
        encoding="utf-8",
    )
    (sample_dir / "ui.ts").write_text(
        "export function render(el: HTMLElement, raw: string) { el.innerHTML = raw; }\n",
        encoding="utf-8",
    )
    (sample_dir / "clean.js").write_text(
        "export function add(a, b) {\n  return a + b;\n}\n",
        encoding="utf-8",
    )
    # Oversized file to verify --max-bytes truncation
    (sample_dir / "huge.py").write_text("# comment line\n" * 200, encoding="utf-8")
    # Binary file and ignored directories should be skipped
    (sample_dir / "blob.py").write_bytes(b"\x00\x01\x02binary")
    ignored = sample_dir / "__pycache__"
    ignored.mkdir()
    (ignored / "skip_me.py").write_text("eval('1+1')\n", encoding="utf-8")
    node_mods = sample_dir / "node_modules"
    node_mods.mkdir()
    (node_mods / "dep.js").write_text("eval('2+2')\n", encoding="utf-8")

    report_md = tmp_path / "audit_report.md"
    report_json = tmp_path / "audit_report.json"

    proc = run_cli(
        PR_AUDIT_SCRIPT,
        [
            "--dir",
            str(sample_dir),
            "--mock-server",
            "--concurrency",
            "8",
            "--max-files",
            "6",
            "--max-bytes",
            "400",
            "--report-md",
            str(report_md),
            "--report-json",
            str(report_json),
        ],
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Aggregate output:" in proc.stdout
    assert "Parallel speedup:" in proc.stdout
    assert "Findings Grouped by Severity:" in proc.stdout
    assert_clean_text(proc.stdout, "pr_audit dir stdout")

    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["errors"] == 0
    assert data["files_total"] == 6
    assert data["files_ok"] == 6
    assert all(r["bytes_sent"] <= 400 for r in data["results"])
    reviewed_files = {r["file"] for r in data["results"]}
    assert "skip_me.py" not in reviewed_files
    assert "dep.js" not in reviewed_files
    assert "blob.py" not in reviewed_files
    # Real loopback HTTP concurrency
    assert data["sum_request_s"] > data["wall_s"]
    assert data["speedup"] > 1.2
    assert data["agg_tok_s"] > 0
    # Findings grouped across multiple severities
    assert data["severity_counts"]["HIGH"] >= 2
    assert data["severity_counts"]["MEDIUM"] >= 2

    # Markdown report checks
    md_text = report_md.read_text(encoding="utf-8")
    assert "# chonk.cpp Offline Code Audit Report" in md_text
    assert "## Per-File Review Table" in md_text
    assert "## Findings by Severity" in md_text
    assert "### HIGH" in md_text
    assert "### MEDIUM" in md_text
    assert_clean_text(md_text, "audit_report.md")
    assert not PRIVATE_PATH_RE.search(md_text), "Markdown report leaked private absolute path"


def test_pr_audit_git_diff_mode_e2e(tmp_path: Path) -> None:
    repo = tmp_path / "git_demo"
    repo.mkdir()

    def git(*git_args: str) -> None:
        res = subprocess.run(
            ["git", *git_args],
            cwd=repo,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert res.returncode == 0, f"git {' '.join(git_args)} failed: {res.stderr}"

    git("init")
    git("config", "user.email", "ci@example.local")
    git("config", "user.name", "CI Tester")

    (repo / "service.py").write_text("def safe(x):\n    return x + 1\n", encoding="utf-8")
    (repo / "helper.cpp").write_text("int add(int a, int b) { return a + b; }\n", encoding="utf-8")
    (repo / "front.ts").write_text("export const ok = (x: string) => x.trim();\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "initial baseline")

    # Introduce changes in all 3 files
    (repo / "service.py").write_text(
        "import subprocess\ndef run_user(cmd):\n    return subprocess.run(cmd, shell=True)\n",
        encoding="utf-8",
    )
    (repo / "helper.cpp").write_text(
        "#include <cstring>\nvoid copy(char* dst, const char* src) { strcpy(dst, src); }\n",
        encoding="utf-8",
    )
    (repo / "front.ts").write_text(
        "export const show = (el: HTMLElement, s: string) => { el.innerHTML = s; };\n",
        encoding="utf-8",
    )

    report_md = tmp_path / "diff_report.md"
    report_json = tmp_path / "diff_report.json"

    proc = run_cli(
        PR_AUDIT_SCRIPT,
        [
            "--git-diff",
            "HEAD",
            "--repo",
            str(repo),
            "--mock-server",
            "--concurrency",
            "8",
            "--report-md",
            str(report_md),
            "--report-json",
            str(report_json),
        ],
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["files_total"] == 3
    assert data["files_ok"] == 3
    assert {r["file"] for r in data["results"]} == {"service.py", "helper.cpp", "front.ts"}
    assert data["severity_counts"]["HIGH"] >= 2
    assert data["severity_counts"]["MEDIUM"] >= 1
    assert data["speedup"] > 1.1
    assert report_md.exists()
    assert_clean_text(report_md.read_text(encoding="utf-8"), "diff_report.md")


def test_pr_audit_finding_parsers() -> None:
    # JSON object inside code fence
    f1, ok1 = audit.parse_findings(
        "a.py",
        '```json\n{"findings": [{"severity": "high", "line": 10, "issue": "Bug", "fix": "Fix it"}]}\n```',
    )
    assert ok1 and len(f1) == 1 and f1[0].severity == "HIGH" and f1[0].line == 10

    # Raw JSON array
    f2, ok2 = audit.parse_findings(
        "b.py",
        '[{"severity": "warning", "line": 4, "issue": "Warn", "fix": "Patch"}]',
    )
    assert ok2 and len(f2) == 1 and f2[0].severity == "MEDIUM"

    # Markdown bullet fallback
    f3, ok3 = audit.parse_findings(
        "c.py",
        "- [LOW] line 22: Trailing debug print | Fix: Remove print call",
    )
    assert ok3 and len(f3) == 1 and f3[0].severity == "LOW" and f3[0].line == 22


# ---------------------------------------------------------------------------
# Hygiene, stdlib-only, and documentation compliance checks
# ---------------------------------------------------------------------------


def test_deliverables_stdlib_only_and_hygiene() -> None:
    stdlib = sys.stdlib_module_names
    for script in (BEST_OF_N_SCRIPT, PR_AUDIT_SCRIPT):
        tree = ast.parse(script.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in stdlib, f"Non-stdlib import '{top}' in {script.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in stdlib, f"Non-stdlib import '{top}' in {script.name}"

    forbidden_terms = [bytes.fromhex(h).decode() for h in ("676c696d6d6572", "6d757365", "74656d69766f72")]
    for path in (BEST_OF_N_SCRIPT, PR_AUDIT_SCRIPT, README_FILE, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        assert_clean_text(text, path.name)
        assert not PRIVATE_PATH_RE.search(text), f"Private path found in {path.name}"
        low = text.lower()
        for term in forbidden_terms:
            assert term not in low, f"Forbidden codename found in {path.name}"

    readme = README_FILE.read_text(encoding="utf-8")
    for required in ("chonk -m", "-np 8", "chonk_swarm_demo.py", "chonk_best_of_n.py", "chonk_pr_audit_swarm.py", "--mock-server"):
        assert required in readme, f"README_WORKFLOWS.md missing '{required}'"
