"""Offline tests for scripts/verify_linux_bundle_isa.py (Issue #6 GFNI/AVX-512 leak guard)."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import verify_linux_bundle_isa as verifier  # noqa: E402


CLEAN_AVX2_DISASM = """
0000000000012340 <tiled_unpack_src0>:
   12340:       vmovdqu (%rdi),%ymm0
   12344:       vpshufb %ymm1,%ymm0,%ymm2
   12349:       vfmadd231ps %ymm3,%ymm2,%ymm4
   1234e:       vcvtph2ps %xmm0,%ymm5
   12353:       shrx   %rax,%rcx,%rdx
   12358:       ret
"""

GFNI_ISSUE6_DISASM = """
0000000000072000 <_ZL17tiled_unpack_src0PK12block_iq2_xsliP15tiled_tile_src0i>:
   72030:       vmovdqu (%rsi),%ymm1
   72034:       vgf2p8affineqb $0x0,%ymm4,%ymm1,%ymm0
   7203b:       ret
"""

AVX512_AND_EVEX_DISASM = """
0000000000010000 <leaky_kernel>:
   10000:       vmovdqu64 (%rdi),%zmm0
   10006:       {evex} vpdpbusd %ymm1,%ymm2,%ymm3
   1000c:       vdpbf16ps %ymm0,%ymm1,%ymm2{%k1}
   10012:       kmovw  %eax,%k1
   10016:       tdpbf16ps %tmm0,%tmm1,%tmm2
   1001c:       ret
"""


def test_clean_avx2_fma_f16c_bmi2_passes() -> None:
    assert verifier.scan_disassembly(CLEAN_AVX2_DISASM) == []


def test_comment_with_zmm_or_gfni_symbol_name_does_not_false_positive() -> None:
    disasm = """
0000000000001000 <cpu_info_dump>:
    1000:       lea    0x1234(%rip),%rdi        # 2234 <str_gfni_avx512_zmm0>
    1007:       call   2000 <puts@plt>
    100c:       ret
"""
    assert verifier.scan_disassembly(disasm) == []


def test_issue6_gfni_vgf2p8affineqb_detected() -> None:
    violations = verifier.scan_disassembly(GFNI_ISSUE6_DISASM)
    assert len(violations) == 1
    assert violations[0].category == "GFNI"
    assert "tiled_unpack_src0" in violations[0].function
    assert "vgf2p8affineqb" in violations[0].line


def test_avx512_evex_vnni_bf16_opmask_amx_detected() -> None:
    violations = verifier.scan_disassembly(AVX512_AND_EVEX_DISASM)
    categories = [v.category for v in violations]
    assert "AVX512-ZMM" in categories
    assert "AVX512-EVEX" in categories
    assert "AVX512-BF16" in categories
    assert "AVX512-OPMASK" in categories
    assert "AMX" in categories


def test_collect_targets_skips_nvidia_cuda_libs_and_symlinks(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "libggml-cpu.so.0.9.11").write_bytes(b"\x7fELF\x02\x01\x01\x00")
    (bin_dir / "llama-server").write_bytes(b"\x7fELF\x02\x01\x01\x00")
    (bin_dir / "libcublasLt.so.12").write_bytes(b"\x7fELF\x02\x01\x01\x00")
    (bin_dir / "libcudart.so.12").write_bytes(b"\x7fELF\x02\x01\x01\x00")
    (bin_dir / "not-an-elf.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    targets = verifier.collect_target_binaries(tmp_path)
    names = [p.name for p in targets]
    assert names == ["libggml-cpu.so.0.9.11", "llama-server"]


def test_verify_bundle_refuses_missing_ggml_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "llama-server").write_bytes(b"\x7fELF\x02\x01\x01\x00")
    fake_objdump = tmp_path / "fake_objdump"
    fake_objdump.write_text("", encoding="utf-8")

    with pytest.raises(RuntimeError, match="no libggml-cpu"):
        verifier.verify_bundle(tmp_path, objdump=str(fake_objdump))
