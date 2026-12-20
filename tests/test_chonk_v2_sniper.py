"""CPU-only pytest suite for chonk.cpp v2 Kernel Sniper Strikes (#1, #2, #3).

Zero GPU usage, zero CUDA runtime execution, zero network calls.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parent.parent
PATCH_V11 = ROOT / "release_bundle" / "chonk-v1.1.patch"
PATCH_BROADENING = ROOT / "patches" / "chonk-v2-broadening.patch"
PATCH_SNIPER = ROOT / "patches" / "chonk-v2-sniper-strikes.patch"
PINNED_BASE_COMMIT = "80ca635e13fe0baadbb82861e5937b0400ce7ba2"


def _find_pinned_llama_repo() -> Path | None:
    candidates: list[Path] = []
    env_repo = os.environ.get("CHONK_LLAMA_SRC")
    if env_repo:
        candidates.append(Path(env_repo))
    candidates.append(ROOT / "llama_src")
    for cand in candidates:
        if not (cand / ".git").exists():
            continue
        chk = subprocess.run(
            ["git", "-C", str(cand), "cat-file", "-e", f"{PINNED_BASE_COMMIT}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.returncode == 0:
            return cand
    return None


def test_sniper_patch_exists_lf_and_no_trailing_whitespace() -> None:
    assert PATCH_SNIPER.is_file(), f"Missing sniper patch: {PATCH_SNIPER}"
    raw = PATCH_SNIPER.read_bytes()
    assert len(raw) > 2000, "Sniper patch unexpectedly small"
    assert b"\r\n" not in raw, "chonk-v2-sniper-strikes.patch must use strict LF line endings"
    assert b"\r" not in raw, "chonk-v2-sniper-strikes.patch must not contain CR bytes"

    text = raw.decode("utf-8")
    trailing_lines: list[int] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.startswith("+") and not line.startswith("+++"):
            if line.endswith(" ") or line.endswith("\t"):
                trailing_lines.append(lineno)
    assert not trailing_lines, f"Trailing whitespace on added lines: {trailing_lines[:10]}"


def test_sniper_patch_expected_files_and_headers() -> None:
    text = PATCH_SNIPER.read_text(encoding="utf-8")
    expected_files = (
        "common/speculative.cpp",
        "ggml/include/ggml-cuda.h",
        "ggml/src/ggml-cuda/ggml-cuda.cu",
        "ggml/src/ggml-cuda/graph.cuh",
        "ggml/src/ggml-cuda/internal-ops.cu",
        "ggml/src/ggml-cuda/internal-ops.cuh",
        "src/llama-context.cpp",
        "src/llama-moe-cache.cpp",
        "src/llama-moe-cache.h",
    )
    actual_files = re.findall(r"^diff --git a/(.+?) b/\1$", text, flags=re.MULTILINE)
    assert set(actual_files) == set(expected_files), (
        f"Unexpected file set in sniper patch: {sorted(actual_files)}"
    )


def test_strike1_graph_cache_headroom_and_default_max_in_graph() -> None:
    text = PATCH_SNIPER.read_text(encoding="utf-8")

    # 128-slot CUDA graph shape cache with optional env override
    assert "static constexpr size_t max_slots = 128;" in text
    assert "std::array<slot, max_slots> slots = {};" in text
    assert "LLAMA_CUDA_GRAPH_SLOTS" in text
    assert "active_slots()" in text

    # Default max_in_graph=32 while keeping LLAMA_MOE_CACHE_MAX_IN_GRAPH override
    assert "static constexpr int64_t default_max_in_graph = max_batch;" in text
    assert "LLAMA_MOE_CACHE_MAX_IN_GRAPH" in text
    assert "return default_max_in_graph;" in text

    # Bit-exact optional draft verify width bucketing
    assert "LLAMA_SPEC_VERIFY_BUCKETS" in text
    assert "common_speculative_bucket_draft_len" in text


def test_strike2_overlapped_selective_prefill_lookahead() -> None:
    text = PATCH_SNIPER.read_text(encoding="utf-8")

    assert "LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD" in text
    assert "LLAMA_MOE_PREFILL_LOOKAHEAD_K" in text
    assert "enabled_default_true(\"LLAMA_MOE_PREFILL_STREAM_LOOKAHEAD\")" in text
    assert "bool llama_moe_cache::prestage_layer(size_t ordinal)" in text
    assert "cache.prestage_layer(j + 1)" in text
    assert "ggml_cuda_prefill_flush" in text
    # Critical correctness invariants:
    # 1) Bounce producer joined before mutating shared plan/stats/transfer state in stage_layer
    assert "if (!p.join())" in text
    # 2) Delta padding checks !used[last], never overwriting a pre-staged selected expert
    assert "const bool pad_next = p.selective && last < lru.n_expert && !used[last];" in text
    # 3) Telemetry keys exposed in MOE_CACHE_STATS
    assert "prefill_lookahead" in text
    assert "prefill_prestaged_pairs" in text
    assert "prefill_prestage_hit_pairs" in text


def test_strike3_per_tensor_split_join_cache_fill() -> None:
    text = PATCH_SNIPER.read_text(encoding="utf-8")

    assert "LLAMA_MOE_CACHE_SPLIT_JOIN" in text
    assert "cache_split_join_enabled" in text
    assert "cache_join_fill_for" in text
    assert "cache_join_fill_at" in text
    assert "cache_join_fills" in text
    assert "cache_fill_unwrap" in text
    assert "cache_node_depends_on_fill" in text
    assert "cache_node_reads_rows" in text
    assert "struct open_fill" in text
    # Fusion safety in ggml-cuda.cu: pre-join sibling MUL_MAT_ID sharing src[2] before ggml_cuda_try_fuse
    assert "sib->op == GGML_OP_MUL_MAT_ID && sib->src[2] == node->src[2]" in text


def test_p1_fix1_unconditional_cuda_device_selection() -> None:
    text = PATCH_SNIPER.read_text(encoding="utf-8")

    # Helper declared in header and implemented in internal-ops.cu
    assert "GGML_BACKEND_API bool ggml_cuda_prefill_set_device(struct ggml_cuda_prefill * p);" in text
    assert "bool ggml_cuda_prefill_set_device(ggml_cuda_prefill * p)" in text
    assert "return p && cudaSetDevice(p->device) == cudaSuccess;" in text
    assert "return ggml_cuda_prefill_set_device(p) &&" in text

    # Producer entry in stage_layer unconditionally selects device even when prestage already waited on free_bank
    assert (
        "if (has_prestage ? !ggml_cuda_prefill_set_device(p.cuda) : !ggml_cuda_prefill_begin(p.cuda, bank))"
        in text
    )
    assert "+        if (!has_prestage && !ggml_cuda_prefill_begin(p.cuda, bank))" not in text


def test_p1_fix2_small_expert_count_clamp_bounds() -> None:
    text = PATCH_SNIPER.read_text(encoding="utf-8")

    assert "if (n_expert <= 0)" in text
    assert "const size_t max_k = std::max<size_t>(1, size_t(n_expert) / 2);" in text
    assert "const size_t min_k = std::min<size_t>(32, max_k);" in text
    assert "+        const size_t min_k = std::min<size_t>(32, size_t(n_expert));" not in text

    # Verify clamp precondition (1 <= min_k <= max_k) holds for all N >= 1 (including Mixtral N=8 and 1 <= N < 64)
    for n_expert in range(1, 513):
        max_k = max(1, n_expert // 2)
        min_k = min(32, max_k)
        assert 1 <= min_k <= max_k, f"Invalid clamp bounds for N={n_expert}: min_k={min_k}, max_k={max_k}"
        for ubatch_tokens in (1, 16, 64, 512, 2048, 8192, 32768):
            raw = (ubatch_tokens * n_expert) // 8192
            k_tok = max(min_k, min(raw, max_k))
            assert min_k <= k_tok <= max_k
            if n_expert >= 64:
                assert min_k == 32 and max_k == n_expert // 2


def test_p1_fix3_ngram_mod_acceptance_accounting_and_result_q_invariant() -> None:
    text = PATCH_SNIPER.read_text(encoding="utf-8")

    assert "virtual void on_draft_truncated(llama_seq_id /*seq_id*/, size_t /*n_draft*/) {}" in text
    assert "void on_draft_truncated(llama_seq_id seq_id, size_t n_draft) override" in text
    assert "sinfos[seq_id].n_draft_last = n_draft;" in text
    assert "impl->on_draft_truncated(seq_id, result.size());" in text
    assert "GGML_ASSERT(result_q.empty() || result_q.size() == result.size());" in text


def test_issue9_borrow_reserve_realloc_and_watch_guards() -> None:
    text = PATCH_SNIPER.read_text(encoding="utf-8")

    # Issue #9: borrow margin (>= 64 MiB), VRAM headroom (>= 256 MiB), and skip borrow on multi-split pp
    assert "moe_borrow_margin(size_t need)" in text
    assert "moe_borrow_budget(" in text
    assert "skipping MoE cache borrowing because pp graph has splits" in text
    assert "insufficient headroom for MoE cache borrowing" in text
    # Unconditional borrow_invalidate() on every sched_graph_realloc before backend_ids_changed early return
    assert "lctx->moe_cache->borrow_invalidate();" in text
    # Atomic rollback in borrow_create if init_dev fails on tight VRAM
    assert "skipping MoE cache borrow" in text
    # CUDA graph cache watches custom/cache_fill src[1] bank pointers too
    assert "uint8_t kind;" in text
    assert "node->op != GGML_OP_CUSTOM" in text


def test_three_patch_stack_clean_apply_from_pinned_base(tmp_path: Path) -> None:
    repo = _find_pinned_llama_repo()
    if repo is None:
        pytest.skip("No local pinned llama.cpp git repository found (set CHONK_LLAMA_SRC to enable)")

    assert PATCH_V11.is_file()
    assert PATCH_BROADENING.is_file()
    assert PATCH_SNIPER.is_file()

    work = tmp_path / "llama_verify"
    subprocess.run(
        ["git", "clone", "--shared", "--no-checkout", str(repo), str(work)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["git", "-C", str(work), "config", "core.longpaths", "true"], check=True)
    subprocess.run(["git", "-C", str(work), "config", "core.autocrlf", "false"], check=True)
    subprocess.run(
        ["git", "-C", str(work), "checkout", "--detach", PINNED_BASE_COMMIT],
        check=True,
        capture_output=True,
        text=True,
    )

    # 1. Base v1.1 patch
    r1 = subprocess.run(
        ["git", "-C", str(work), "apply", "--whitespace=nowarn", str(PATCH_V11)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode == 0, f"v1.1 patch apply failed: {r1.stderr}"

    # 2. v2 broadening patch
    r2 = subprocess.run(
        ["git", "-C", str(work), "apply", "--whitespace=error", str(PATCH_BROADENING)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, f"v2 broadening patch apply failed: {r2.stderr}"

    # 3. v2 sniper strikes patch: --check and apply with --whitespace=error
    r3_chk = subprocess.run(
        ["git", "-C", str(work), "apply", "--whitespace=error", "--check", str(PATCH_SNIPER)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r3_chk.returncode == 0, f"sniper patch --check failed: {r3_chk.stderr}"

    r3 = subprocess.run(
        ["git", "-C", str(work), "apply", "--whitespace=error", str(PATCH_SNIPER)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r3.returncode == 0, f"sniper patch apply failed: {r3.stderr}"

    # Verify slot clamp from broadening patch remains strictly intact alongside default_max_in_graph=32
    moe_cache_cpp = (work / "src" / "llama-moe-cache.cpp").read_text(encoding="utf-8")
    assert "static constexpr int64_t default_max_in_graph = max_batch;" in moe_cache_cpp
    assert "g.n_slots / n_expert_used" in moe_cache_cpp
    assert "std::clamp<int64_t>(val, 1, max_batch)" in moe_cache_cpp

    # Verify all 3 P1 fixes in the fully patched tree
    assert "has_prestage ? !ggml_cuda_prefill_set_device(p.cuda) : !ggml_cuda_prefill_begin(p.cuda, bank)" in moe_cache_cpp
    assert "const size_t max_k = std::max<size_t>(1, size_t(n_expert) / 2);" in moe_cache_cpp
    assert "const size_t min_k = std::min<size_t>(32, max_k);" in moe_cache_cpp

    speculative_cpp = (work / "common" / "speculative.cpp").read_text(encoding="utf-8")
    assert "impl->on_draft_truncated(seq_id, result.size());" in speculative_cpp
    assert "sinfos[seq_id].n_draft_last = n_draft;" in speculative_cpp
    assert "GGML_ASSERT(result_q.empty() || result_q.size() == result.size());" in speculative_cpp
