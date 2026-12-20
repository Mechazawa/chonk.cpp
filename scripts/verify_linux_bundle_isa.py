#!/usr/bin/env python3
"""Verify staged Linux x86-64 release binaries do not leak host-only CPU instructions.

Checks compiled chonk.cpp/ggml/llama ELF binaries with `objdump -d` and fails closed if
any instruction outside the portable x86-64 AVX2/FMA/F16C/BMI2 baseline (GFNI, AVX-512,
AVX-VNNI, AMX) is present. Third-party CUDA redistributable libraries (libcudart,
libcublas, libcublasLt, libnccl) are skipped because NVIDIA ships its own CPUID-guarded
dispatch inside those blobs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import sys

ELF_MAGIC = b"\x7fELF"

# Third-party NVIDIA toolkit redistributables use internal runtime CPUID dispatch.
SKIP_PREFIXES = (
    "libcudart.so",
    "libcublas.so",
    "libcublasLt.so",
    "libnccl.so",
)

# Forbidden mnemonics (lowercased first token of an instruction in objdump output).
FORBIDDEN_MNEMONIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("GFNI", re.compile(r"^v?gf2p8(?:affine(?:inv)?qb|mulb)$")),
    ("AVX-VNNI/AVX512-VNNI", re.compile(r"^vpdp(?:busd|busds|wssd|wssds|bssd|bssds|bsud|bsuds|buud|buuds)$")),
    ("AVX512-BF16", re.compile(r"^(?:vdpbf16ps|vcvtne2?ps2bf16)$")),
    ("AVX512-VBMI", re.compile(r"^vperm(?:b|i2b|t2b|w|i2w|t2w)$")),
    ("AVX512-VPOPCNTDQ/BITALG", re.compile(r"^vpopcnt[bwdq]$")),
    ("AVX512-OPMASK", re.compile(r"^k(?:mov|and|andn|or|xor|xnor|not|add|shiftl|shiftr|test|ortest|unpck)[bwdq]$")),
    ("AMX", re.compile(r"^(?:ldtilecfg|sttilecfg|tile(?:loadd|loaddt1|stored|release|zero)|tdp(?:bssd|bsud|busd|buud|bf16ps|fp16ps))$")),
)

# Forbidden AVX-512 register/mask operands in AT&T or Intel syntax.
FORBIDDEN_OPERAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AVX512-ZMM", re.compile(r"(?:^|[\s,(\[])%?zmm(?:[12]?[0-9]|3[01])\b")),
    ("AVX512-OPMASK", re.compile(r"\{%?[kK][1-7]\}")),
    ("AVX512-OPMASK", re.compile(r"(?:^|[\s,])%k[0-7]\b")),
)

FUNC_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
INSN_LINE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+((?:\{[a-zA-Z0-9_]+\}\s+)*)([a-zA-Z][a-zA-Z0-9_]*)(?:\s+(.*))?$"
)


@dataclass(frozen=True)
class Violation:
    category: str
    function: str
    line: str


def is_elf_file(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        with path.open("rb") as fh:
            return fh.read(4) == ELF_MAGIC
    except OSError:
        return False


def should_skip_binary(name: str) -> bool:
    return any(name.startswith(prefix) for prefix in SKIP_PREFIXES)


def scan_disassembly(disasm: str, max_violations: int = 20) -> list[Violation]:
    """Scan `objdump -d --no-show-raw-insn` output for disallowed x86-64 extensions."""
    violations: list[Violation] = []
    current_func = "<unknown>"
    for raw_line in disasm.splitlines():
        header = FUNC_HEADER_RE.match(raw_line)
        if header:
            current_func = header.group(1)
            continue

        match = INSN_LINE_RE.match(raw_line)
        if not match:
            continue

        prefixes = (match.group(1) or "").lower()
        mnemonic = match.group(2).lower()
        operands = (match.group(3) or "").lower()
        # Strip trailing objdump `# 0x... <symbol>` comments so symbol names never false-positive.
        operands_clean = operands.split("#", 1)[0].strip()

        matched_category: str | None = None
        if "{evex}" in prefixes:
            matched_category = "AVX512-EVEX"

        if matched_category is None:
            for category, pattern in FORBIDDEN_MNEMONIC_PATTERNS:
                if pattern.match(mnemonic):
                    matched_category = category
                    break

        if matched_category is None and operands_clean:
            for category, pattern in FORBIDDEN_OPERAND_PATTERNS:
                if pattern.search(operands_clean):
                    matched_category = category
                    break

        if matched_category is not None:
            violations.append(
                Violation(
                    category=matched_category,
                    function=current_func,
                    line=raw_line.strip(),
                )
            )
            if len(violations) >= max_violations:
                break

    return violations


def collect_target_binaries(root: Path) -> list[Path]:
    """Return non-symlink chonk/ggml/llama ELF files under root (or root itself if a file)."""
    if root.is_file():
        if not is_elf_file(root):
            raise ValueError(f"not an ELF binary: {root}")
        return [root]

    bin_dir = root / "bin" if (root / "bin").is_dir() else root
    targets: list[Path] = []
    for entry in sorted(bin_dir.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            continue
        if should_skip_binary(entry.name):
            continue
        if is_elf_file(entry):
            targets.append(entry)
    return targets


def verify_bundle(
    root: Path,
    *,
    objdump: str = "objdump",
    require_ggml_cpu: bool = True,
) -> tuple[int, list[tuple[Path, list[Violation]]]]:
    objdump_path = shutil.which(objdump) if Path(objdump).name == objdump else objdump
    if not objdump_path or not Path(objdump_path).is_file():
        raise RuntimeError(f"objdump not found: {objdump!r}")

    targets = collect_target_binaries(root)
    if not targets:
        raise RuntimeError(f"no ELF binaries found under {root}")

    if require_ggml_cpu and not any("libggml-cpu" in p.name for p in targets):
        raise RuntimeError(f"no libggml-cpu*.so* found under {root}; refusing vacuous pass")

    failures: list[tuple[Path, list[Violation]]] = []
    for binary in targets:
        proc = subprocess.run(
            [objdump_path, "-d", "--no-show-raw-insn", str(binary)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"objdump failed for {binary}: {proc.stderr.strip()}")
        violations = scan_disassembly(proc.stdout)
        if violations:
            failures.append((binary, violations))

    return len(targets), failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify staged Linux x86-64 binaries stay within portable AVX2/FMA baseline."
    )
    parser.add_argument("target", type=Path, help="Staged bundle dir, bin dir, or single ELF file")
    parser.add_argument("--objdump", default="objdump", help="Path to objdump binary")
    parser.add_argument(
        "--allow-missing-ggml-cpu",
        action="store_true",
        help="Allow scanning a single non-ggml-cpu ELF binary",
    )
    args = parser.parse_args(argv)

    require_cpu = not args.allow_missing_ggml_cpu and not args.target.is_file()
    try:
        checked, failures = verify_bundle(
            args.target,
            objdump=args.objdump,
            require_ggml_cpu=require_cpu,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if failures:
        for binary, violations in failures:
            print(f"FAIL: {binary.name} contains disallowed host-only instructions:", file=sys.stderr)
            for item in violations:
                print(f"  [{item.category}] {item.function}: {item.line}", file=sys.stderr)
        return 1

    print(f"OK: verified {checked} Linux ELF binaries (0 GFNI/AVX-512/AVX-VNNI/AMX instructions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
