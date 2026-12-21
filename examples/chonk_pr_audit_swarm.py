"""Parallel 100%-offline multi-file code and PR auditor for a local chonk.cpp server.

Python 3.10+ stdlib only (no external packages). Works on Windows and Linux.
Scans either a directory (--dir) or a git diff (--git-diff) and fans out concurrent
code review requests against one local chonk.cpp server. Zero code leaves the machine.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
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


DEFAULT_EXTENSIONS = (
    ".py",
    ".cpp",
    ".cc",
    ".cxx",
    ".c",
    ".h",
    ".hpp",
    ".cu",
    ".cuh",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".rs",
    ".go",
    ".java",
    ".sh",
)

IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    "build",
    "dist",
    "target",
    ".venv",
    "venv",
    ".tox",
}

SEVERITY_ORDER = ("HIGH", "MEDIUM", "LOW", "INFO")


@dataclass(frozen=True)
class AuditTarget:
    path: str
    content: str
    original_bytes: int
    truncated: bool
    source_kind: str  # "file" or "diff"


@dataclass(frozen=True)
class Finding:
    file: str
    severity: str
    line: int
    issue: str
    fix: str


@dataclass
class FileReviewResult:
    worker_id: int
    file: str
    bytes_sent: int
    truncated: bool
    tokens: int
    request_s: float
    tok_s: float
    status: str  # OK, REQ_ERR, PARSE_WARN
    findings: list[Finding]
    note: str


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


def is_loopback_url(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def truncate_text_bytes(text: str, max_bytes: int) -> tuple[str, bool]:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text, False
    marker = "\n[TRUNCATED]\n"
    marker_bytes = len(marker.encode("utf-8"))
    budget = max(0, max_bytes - marker_bytes)
    sliced = raw[:budget].decode("utf-8", errors="ignore")
    return sliced + marker, True


def collect_dir_targets(
    root_dir: Path,
    extensions: tuple[str, ...],
    max_files: int,
    max_bytes: int,
) -> list[AuditTarget]:
    if not root_dir.exists() or not root_dir.is_dir():
        raise ValueError(f"Directory does not exist: {root_dir}")
    ext_set = {e.lower() if e.startswith(".") else "." + e.lower() for e in extensions}
    collected: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for fname in sorted(filenames):
            p = Path(dirpath) / fname
            if p.suffix.lower() in ext_set:
                collected.append(p)

    targets: list[AuditTarget] = []
    for path in collected:
        if len(targets) >= max_files:
            break
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace")
        if not text.strip():
            continue
        bounded, truncated = truncate_text_bytes(text, max_bytes)
        rel = path.relative_to(root_dir).as_posix()
        targets.append(
            AuditTarget(
                path=rel,
                content=bounded,
                original_bytes=len(raw),
                truncated=truncated,
                source_kind="file",
            )
        )
    return targets


def split_git_diff(diff_text: str, max_files: int, max_bytes: int) -> list[AuditTarget]:
    """Split a unified `git diff` into per-file AuditTarget chunks."""
    if not diff_text.strip():
        return []
    parts = re.split(r"(?m)^(?=diff --git )", diff_text)
    targets: list[AuditTarget] = []
    for chunk in parts:
        chunk = chunk.strip("\r\n")
        if not chunk.startswith("diff --git "):
            continue
        header = chunk.splitlines()[0]
        match = re.match(r"^diff --git a/(.+?) b/(.+)$", header)
        rel_path = match.group(2) if match else header
        if "Binary files " in chunk and "@@" not in chunk:
            continue
        raw_len = len(chunk.encode("utf-8", errors="replace"))
        bounded, truncated = truncate_text_bytes(chunk, max_bytes)
        targets.append(
            AuditTarget(
                path=rel_path,
                content=bounded,
                original_bytes=raw_len,
                truncated=truncated,
                source_kind="diff",
            )
        )
        if len(targets) >= max_files:
            break
    return targets


def collect_git_diff_targets(
    ref: str,
    repo_dir: Path,
    max_files: int,
    max_bytes: int,
) -> list[AuditTarget]:
    cmd = ["git", "diff", "--no-color", "--unified=3"]
    if ref in ("staged", "--staged", "--cached"):
        cmd.append("--cached")
    else:
        cmd.append(ref)
    proc = subprocess.run(
        cmd,
        cwd=repo_dir,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"git diff failed (exit {proc.returncode}): {err}")
    return split_git_diff(proc.stdout, max_files=max_files, max_bytes=max_bytes)


def build_review_prompt(target: AuditTarget) -> str:
    numbered_lines = "\n".join(
        f"{idx:4d} | {line}" for idx, line in enumerate(target.content.splitlines(), start=1)
    )
    kind_label = "git diff" if target.source_kind == "diff" else "source file"
    return (
        f"Review this {kind_label} for bugs, security risks, concurrency hazards, and resource leaks.\n"
        f"File: {target.path}\n"
        "Respond ONLY with a JSON object of the form:\n"
        '{"findings": [{"severity": "HIGH|MEDIUM|LOW|INFO", "line": 12, "issue": "...", "fix": "..."}]}\n'
        'If there are no notable issues, return {"findings": []}.\n'
        "Keep each issue and fix concise (one sentence).\n\n"
        f"```\n{numbered_lines}\n```"
    )


def normalize_severity(raw: Any) -> str:
    val = str(raw or "INFO").strip().upper()
    if val in ("CRITICAL", "ERROR", "HIGH", "SEVERE"):
        return "HIGH"
    if val in ("WARN", "WARNING", "MEDIUM", "MED"):
        return "MEDIUM"
    if val in ("LOW", "MINOR"):
        return "LOW"
    return "INFO"


def parse_findings(file_path: str, text: str) -> tuple[list[Finding], bool]:
    """Parse structured JSON findings with graceful markdown fallback."""
    fenced = re.findall(r"```(?:json)?[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = fenced + [text.strip()]
    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        parsed: Any = None
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            # Try locating outermost JSON object or array
            obj_match = re.search(r"(\{.*\}|\[.*\])", cand, flags=re.DOTALL)
            if obj_match:
                try:
                    parsed = json.loads(obj_match.group(1))
                except json.JSONDecodeError:
                    parsed = None
        if parsed is None:
            continue
        items: Any = None
        if isinstance(parsed, dict) and isinstance(parsed.get("findings"), list):
            items = parsed["findings"]
        elif isinstance(parsed, list):
            items = parsed
        if items is not None:
            out: list[Finding] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    line_no = int(item.get("line") or 0)
                except (TypeError, ValueError):
                    line_no = 0
                issue = str(item.get("issue") or item.get("message") or "").strip()
                fix = str(item.get("fix") or item.get("suggestion") or "").strip()
                if not issue:
                    continue
                out.append(
                    Finding(
                        file=file_path,
                        severity=normalize_severity(item.get("severity")),
                        line=max(0, line_no),
                        issue=issue,
                        fix=fix or "Review and address manually.",
                    )
                )
            return out, True

    # Fallback: parse markdown bullets like "- [HIGH] line 14: issue text | Fix: fix text"
    fallback: list[Finding] = []
    bullet_re = re.compile(
        r"^\s*[-*]\s*\[?(HIGH|MEDIUM|LOW|INFO|CRITICAL|WARNING)\]?\s*"
        r"(?:line\s+(\d+))?\s*[:\-]?\s*(.+)$",
        flags=re.IGNORECASE,
    )
    for raw_line in text.splitlines():
        m = bullet_re.match(raw_line)
        if not m:
            continue
        sev = normalize_severity(m.group(1))
        line_no = int(m.group(2)) if m.group(2) else 0
        body = m.group(3).strip()
        if "| fix:" in body.lower():
            parts = re.split(r"\|\s*fix:\s*", body, maxsplit=1, flags=re.IGNORECASE)
            issue, fix = parts[0].strip(), parts[1].strip()
        else:
            issue, fix = body, "Review and address manually."
        fallback.append(Finding(file=file_path, severity=sev, line=line_no, issue=issue, fix=fix))
    return fallback, bool(fallback)


def call_chat_completion(
    endpoint: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
) -> tuple[str, int]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are an offline static code reviewer. Output concise valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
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
                chunks.append((choices[0].get("message") or {}).get("content") or "")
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


# --- Built-in CPU-only Mock Review Server ---

_MOCK_RULES: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(r"\beval\s*\(|\bexec\s*\("),
        "HIGH",
        "Dynamic code execution via eval/exec risks arbitrary code injection.",
        "Replace eval/exec with ast.literal_eval or an explicit parser.",
    ),
    (
        re.compile(r"shell\s*=\s*True"),
        "HIGH",
        "Subprocess invoked with shell=True enables shell command injection.",
        "Pass an explicit argument list with shell=False.",
    ),
    (
        re.compile(r"\bstrcpy\s*\(|\bsprintf\s*\(|\bgets\s*\("),
        "HIGH",
        "Unbounded C string copy risks stack or heap buffer overflow.",
        "Use bounded alternatives such as snprintf or std::string.",
    ),
    (
        re.compile(r"except\s*:\s*$"),
        "MEDIUM",
        "Bare except clause suppresses KeyboardInterrupt and hides unexpected bugs.",
        "Catch specific exception types such as ValueError or OSError.",
    ),
    (
        re.compile(r"innerHTML\s*="),
        "MEDIUM",
        "Direct assignment to innerHTML can introduce cross-site scripting (XSS).",
        "Use textContent or sanitize HTML before insertion.",
    ),
    (
        re.compile(r"cudaMemcpy\b(?!.*cudaError|.*CHECK)"),
        "MEDIUM",
        "CUDA memory copy call does not appear to check the returned error status.",
        "Check cudaError_t return value and propagate errors cleanly.",
    ),
    (
        re.compile(r"\bTODO\b|\bFIXME\b"),
        "LOW",
        "Unresolved TODO/FIXME marker remains in reviewed code.",
        "Resolve the pending task or track it in an issue before merging.",
    ),
]


def _synthesize_mock_review(prompt: str) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    code_match = re.search(r"```\n(.*?)\n```", prompt, flags=re.DOTALL)
    body = code_match.group(1) if code_match else prompt
    for raw_line in body.splitlines():
        m = re.match(r"^\s*(\d+)\s*\|\s*(.*)$", raw_line)
        line_no = int(m.group(1)) if m else 1
        code_line = m.group(2) if m else raw_line
        for pattern, severity, issue, fix in _MOCK_RULES:
            if pattern.search(code_line):
                findings.append(
                    {
                        "severity": severity,
                        "line": line_no,
                        "issue": issue,
                        "fix": fix,
                    }
                )
    if not findings and "[TRUNCATED]" in body:
        findings.append(
            {
                "severity": "INFO",
                "line": 1,
                "issue": "File exceeded max-bytes budget and was truncated for review.",
                "fix": "Split oversized module or raise --max-bytes for full coverage.",
            }
        )
    return {"findings": findings[:6]}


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
        review_obj = _synthesize_mock_review(prompt)
        payload_text = json.dumps(review_obj, indent=2)
        lines = payload_text.splitlines(keepends=True)
        chunks = [line for line in lines if line]
        token_count = max(len(re.findall(r"\w+|[^\w\s]", payload_text)), len(chunks))
        # Ensure each mock review takes ~0.10-0.16s so concurrency overlap is measurable on CPU.
        step_delay = max(0.008, 0.12 / max(1, len(chunks)))

        if not req.get("stream", False):
            time.sleep(step_delay * len(chunks))
            body = json.dumps(
                {
                    "id": "mock-audit",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": payload_text}, "finish_reason": "stop"}
                    ],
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


def run_audit_swarm(
    endpoint: str,
    model: str,
    targets: list[AuditTarget],
    concurrency: int,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    results: list[FileReviewResult] = []

    def review_one(idx: int, target: AuditTarget) -> FileReviewResult:
        prompt = build_review_prompt(target)
        bytes_sent = len(target.content.encode("utf-8", errors="replace"))
        t0 = time.perf_counter()
        try:
            raw_text, tokens = call_chat_completion(
                endpoint=endpoint,
                model=model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
            )
            req_s = time.perf_counter() - t0
        except (OSError, urllib.error.URLError, ValueError, RuntimeError) as exc:
            req_s = time.perf_counter() - t0
            return FileReviewResult(
                worker_id=idx + 1,
                file=target.path,
                bytes_sent=bytes_sent,
                truncated=target.truncated,
                tokens=0,
                request_s=req_s,
                tok_s=0.0,
                status="REQ_ERR",
                findings=[],
                note=str(exc)[:64],
            )

        tok_s = tokens / req_s if req_s > 0 else 0.0
        findings, parsed_ok = parse_findings(target.path, raw_text)
        status = "OK" if parsed_ok else "PARSE_WARN"
        note = "truncated" if target.truncated else ("clean" if not findings else f"{len(findings)} finding(s)")
        if not parsed_ok:
            note = "unstructured response"
        return FileReviewResult(
            worker_id=idx + 1,
            file=target.path,
            bytes_sent=bytes_sent,
            truncated=target.truncated,
            tokens=tokens,
            request_s=req_s,
            tok_s=tok_s,
            status=status,
            findings=findings,
            note=note,
        )

    wall_start = time.perf_counter()
    worker_count = max(1, min(concurrency, len(targets)))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futs = [pool.submit(review_one, idx, target) for idx, target in enumerate(targets)]
        for fut in as_completed(futs):
            results.append(fut.result())
    wall_s = time.perf_counter() - wall_start
    results.sort(key=lambda r: r.worker_id)

    sum_request_s = sum(r.request_s for r in results)
    total_tokens = sum(r.tokens for r in results)
    agg_tok_s = total_tokens / wall_s if wall_s > 0 else 0.0
    speedup = sum_request_s / wall_s if wall_s > 0 else 0.0

    grouped: dict[str, list[dict[str, Any]]] = {sev: [] for sev in SEVERITY_ORDER}
    for res in results:
        for f in res.findings:
            grouped[f.severity].append(asdict(f))

    return {
        "files_total": len(targets),
        "files_ok": sum(1 for r in results if r.status != "REQ_ERR"),
        "errors": sum(1 for r in results if r.status == "REQ_ERR"),
        "concurrency": concurrency,
        "wall_s": round(wall_s, 4),
        "sum_request_s": round(sum_request_s, 4),
        "speedup": round(speedup, 2),
        "total_tokens": total_tokens,
        "agg_tok_s": round(agg_tok_s, 2),
        "severity_counts": {sev: len(grouped[sev]) for sev in SEVERITY_ORDER},
        "findings_by_severity": grouped,
        "results": [
            {
                "worker_id": r.worker_id,
                "file": r.file,
                "bytes_sent": r.bytes_sent,
                "truncated": r.truncated,
                "tokens": r.tokens,
                "request_s": round(r.request_s, 4),
                "tok_s": round(r.tok_s, 2),
                "status": r.status,
                "findings_count": len(r.findings),
                "note": r.note,
            }
            for r in results
        ],
    }


def format_terminal_report(
    report: dict[str, Any],
    mode_label: str,
    source_label: str,
    endpoint: str,
    report_md: Path | None,
) -> str:
    lines: list[str] = []
    lines.append("=" * 98)
    lines.append(f"chonk.cpp Offline PR/Code Audit Swarm | {mode_label} | Source: {source_label}")
    lines.append(
        f"Endpoint: {endpoint} | Files: {report['files_ok']}/{report['files_total']} | "
        f"Concurrency: {report['concurrency']}"
    )
    lines.append("=" * 98)
    lines.append(
        f"{'Worker':<7} {'File':<36} {'Bytes':>7} {'Tokens':>7} {'Req(s)':>7} {'Tok/s':>7} {'Finds':>6}  {'Status'}"
    )
    lines.append("-" * 98)
    for row in report["results"]:
        fname = row["file"]
        if len(fname) > 36:
            fname = "..." + fname[-33:]
        lines.append(
            f"#{row['worker_id']:<6} {fname:<36} {row['bytes_sent']:>7} {row['tokens']:>7} "
            f"{row['request_s']:>7.3f} {row['tok_s']:>7.1f} {row['findings_count']:>6}  {row['status']}"
        )
    lines.append("-" * 98)
    counts = report["severity_counts"]
    lines.append(
        f"Severity counts: HIGH={counts['HIGH']}  MEDIUM={counts['MEDIUM']}  "
        f"LOW={counts['LOW']}  INFO={counts['INFO']}"
    )
    lines.append(
        f"Wall clock: {report['wall_s']:.3f}s | Serial sum: {report['sum_request_s']:.3f}s | "
        f"Parallel speedup: {report['speedup']:.2f}x | Aggregate output: {report['agg_tok_s']:.1f} tok/s "
        f"({report['total_tokens']} tokens)"
    )
    if report_md is not None:
        lines.append(f"Markdown report written to: {report_md}")
    lines.append("=" * 98)

    total_findings = sum(counts.values())
    if total_findings == 0:
        lines.append("Findings: None reported.")
    else:
        lines.append("Findings Grouped by Severity:")
        for sev in SEVERITY_ORDER:
            items = report["findings_by_severity"][sev]
            if not items:
                continue
            lines.append(f"  [{sev}] ({len(items)})")
            for item in items:
                loc = f"{item['file']}:{item['line']}" if item["line"] else item["file"]
                lines.append(f"    - {loc}: {item['issue']}")
                lines.append(f"      Fix: {item['fix']}")
    return "\n".join(lines)


def render_markdown_report(
    report: dict[str, Any],
    mode_label: str,
    source_label: str,
) -> str:
    counts = report["severity_counts"]
    lines: list[str] = [
        "# chonk.cpp Offline Code Audit Report",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Mode | {mode_label} |",
        f"| Source | `{source_label}` |",
        f"| Files Reviewed | {report['files_ok']} / {report['files_total']} |",
        f"| Concurrency | {report['concurrency']} |",
        f"| Wall Clock | {report['wall_s']:.3f}s |",
        f"| Serial Request Sum | {report['sum_request_s']:.3f}s |",
        f"| Parallel Speedup | {report['speedup']:.2f}x |",
        f"| Aggregate Output | {report['agg_tok_s']:.1f} tok/s ({report['total_tokens']} tokens) |",
        f"| Findings (HIGH / MEDIUM / LOW / INFO) | {counts['HIGH']} / {counts['MEDIUM']} / {counts['LOW']} / {counts['INFO']} |",
        "",
        "## Per-File Review Table",
        "",
        "| Worker | File | Bytes | Tokens | Req (s) | Tok/s | Findings | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["results"]:
        lines.append(
            f"| #{row['worker_id']} | `{row['file']}` | {row['bytes_sent']} | {row['tokens']} | "
            f"{row['request_s']:.3f} | {row['tok_s']:.1f} | {row['findings_count']} | {row['status']} |"
        )
    lines.append("")
    lines.append("## Findings by Severity")
    lines.append("")
    if sum(counts.values()) == 0:
        lines.append("No findings reported.")
        lines.append("")
    else:
        for sev in SEVERITY_ORDER:
            items = report["findings_by_severity"][sev]
            if not items:
                continue
            lines.append(f"### {sev} ({len(items)})")
            lines.append("")
            for item in items:
                loc = f"`{item['file']}:{item['line']}`" if item["line"] else f"`{item['file']}`"
                lines.append(f"- {loc}: {item['issue']} **Fix:** {item['fix']}")
            lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Parallel 100%-offline multi-file code and PR auditor for a local chonk.cpp server. "
            "Scans --dir or --git-diff and fans out concurrent review requests locally."
        ),
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dir", dest="scan_dir", type=Path, help="Directory of source files to audit recursively.")
    src.add_argument(
        "--git-diff",
        dest="git_diff",
        type=str,
        help="Git ref/range to diff and review per file (e.g. HEAD, HEAD~1..HEAD, main, or staged).",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="Git repository directory used with --git-diff (default: current directory).",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Local OpenAI-compatible server base URL.")
    parser.add_argument("--model", default="local-model", help="Model identifier sent in API payload.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Maximum concurrent in-flight review requests (default: 8).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=16,
        help="Maximum number of files to review (default: 16).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=12000,
        help="Maximum UTF-8 bytes sent per file or diff hunk (default: 12000).",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        default=",".join(DEFAULT_EXTENSIONS),
        help="Comma-separated file extensions for --dir scans.",
    )
    parser.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature (default: 0.1).")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per file (default: 512).")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds (default: 120).")
    parser.add_argument("--report-md", type=Path, default=None, help="Write structured Markdown audit report to path.")
    parser.add_argument("--report-json", type=Path, default=None, help="Write full audit report JSON to path.")
    parser.add_argument(
        "--mock-server",
        action="store_true",
        help="Start a built-in CPU-only loopback mock server for zero-GPU CI testing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.concurrency < 1 or args.max_files < 1 or args.max_bytes < 64:
        parser.error("--concurrency >= 1, --max-files >= 1, and --max-bytes >= 64 are required")
    if args.max_tokens < 1 or args.timeout <= 0:
        parser.error("--max-tokens and --timeout must be positive")

    extensions = tuple(e.strip() for e in args.extensions.split(",") if e.strip())
    try:
        if args.scan_dir is not None:
            targets = collect_dir_targets(
                root_dir=args.scan_dir,
                extensions=extensions,
                max_files=args.max_files,
                max_bytes=args.max_bytes,
            )
            source_label = f"dir:{args.scan_dir.name or '.'}"
        else:
            targets = collect_git_diff_targets(
                ref=args.git_diff,
                repo_dir=args.repo,
                max_files=args.max_files,
                max_bytes=args.max_bytes,
            )
            source_label = f"git-diff:{args.git_diff}"
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Error collecting targets: {exc}", file=sys.stderr)
        return 2

    if not targets:
        print(f"No reviewable files found for {source_label}.")
        return 0

    ctx = mock_server() if args.mock_server else contextlib.nullcontext(args.url)
    with ctx as base_url:
        try:
            endpoint = normalize_chat_url(base_url)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if args.mock_server:
            mode_label = "CPU MOCK (100% OFFLINE)"
        elif is_loopback_url(base_url):
            mode_label = "100% OFFLINE LOCAL"
        else:
            mode_label = "LIVE REMOTE SERVER"

        report = run_audit_swarm(
            endpoint=endpoint,
            model=args.model,
            targets=targets,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
        )

    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        md_text = render_markdown_report(report, mode_label=mode_label, source_label=source_label)
        args.report_md.write_text(md_text, encoding="utf-8")

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        format_terminal_report(
            report=report,
            mode_label=mode_label,
            source_label=source_label,
            endpoint=endpoint,
            report_md=args.report_md,
        )
    )
    return 0 if report["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
