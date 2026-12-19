# chonk.cpp

**High-speed inference for oversized sparse MoE models on a single GPU — built as a drop-in upgrade to `llama.cpp`.**

Run a **49.7 GiB, 95B Mixture-of-Experts model** (`NemoChonk-Nano-95B-A7B`) on a single **24 GB RTX 3090** at **108.2 tok/s** on diverse 4K prose (**119.3 tok/s** warm short code), scaling to **171.4 tok/s** on RTX 5090 and **266.3 tok/s** (1-user) / **637.4 tok/s** (8-user) on a 96 GB RTX PRO 6000 Max-Q.

[Install](#1-line-install) | [What Fits My GPU?](#what-fits-my-gpu) | [Single-GPU Benchmarks](#single-gpu-benchmarks) | [Controlled Speedups](#controlled-same-host-speedups) | [Quality & Fidelity](#quality-and-fidelity) | [8-User Serving](#concurrent-8-user-serving) | [Linux Source Build](docs/LINUX.md)

![Single-GPU Scaling — 95B Model on One RTX 3090 (12 GB to 96 GB)](docs/visuals_v2/card1_v2_multigpu_scaling.png)

## 1-Line Install

Prebuilt self-contained binaries (CUDA 12.8 and Vulkan) with fail-closed `SHA256SUMS.txt` verification and atomic rollback on upgrades (Python 3 and model weights are separate prerequisites; current published release is `v1.1.0`, with `v1.2.0` prebuilt binaries built from this tree):

**Linux:**
```bash
curl -fsSL https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.ps1 | iex
```

**Launch with one command** (`chonk_launch.py` auto-detects GPU VRAM tier, OS headroom, CPU cores, and GGUF architecture):
```bash
chonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
      --draft /path/to/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf
```

- **Weights:** Download the pinned [NemoChonk-Nano-95B Q8_0-MXFP4 + MTP-2 draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF) (`49.72 GiB` target + `1.80 GiB` draft = `51.51 GiB` combined files).
- **Build from source on Linux:** `./scripts/build_linux_cuda.sh --v1.2` (see [docs/LINUX.md](docs/LINUX.md)).
- **Google Colab G4 (96 GB RTX PRO 6000):** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/V3sr/chonk.cpp/blob/main/release_bundle/colab_g4_nemochonk_nano.ipynb) [G4 setup guide](release_bundle/COLAB_G4_GUIDE.md)

## What Fits My GPU?

| GPU Tier | Mode | Recommended Host RAM | Measured Diverse 4K | Measured Warm Code |
| --- | --- | --- | ---: | ---: |
| **12 GB** (RTX 3060) | GPU hot cache + Host RAM offload | 64 GB+ | 18.3 tok/s | 19.2 tok/s |
| **16 GB** (RTX A4000) | GPU hot cache + Host RAM offload | 64 GB+ | 54.4 tok/s | 64.3 tok/s |
| **24 GB** (RTX 3090 / 4090) | GPU hot cache + Host RAM offload | 64 GB+ | **108.2 – 112.2 tok/s** | **119.3 – 134.3 tok/s** |
| **32 GB** (RTX 5090) | GPU hot cache + Host RAM offload | 64 GB+ | 122.0 tok/s | 171.4 tok/s |
| **48 GB** (RTX A6000) | GPU hot cache + Host RAM offload | 64 GB+ | 132.1 tok/s | 127.3 tok/s |
| **96 GB** (RTX PRO 6000 Max-Q) | 100% VRAM-resident (`55.4 GiB` peak) | 32 GB+ | — | **266.3 tok/s** (`637.4` 8-user) |

## Single-GPU Benchmarks

All measurements below come from SHA-256 checksummed live receipts in `docs/receipts/` using `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4` + `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp` (`q8_0` KV, `--temp 0 --seed 35028`). The six PCIe-offloaded Linux runs used a source build pinned to `72aae5a0` (`v1.1`, predating the optional Sniper patch; 8K context on 12 GB, 16K context on 16–48 GB, separate cloud hosts with 252–1,008 GiB RAM):

| GPU (VRAM) | Diverse 4K Decode | Warm Short Code | Repeated 4K Decode | Diverse 4K Prefill | 8-User Wall (MTP-2 ON) | Receipt |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| RTX 3060 (12 GB) | 18.3 tok/s | 19.2 tok/s | 21.0 tok/s | 389 tok/s | 23.5 tok/s | [receipt](docs/receipts/vast_rtx3060_12gb_v1_1_receipt.json) |
| RTX A4000 (16 GB) | 54.4 tok/s | 64.3 tok/s | 67.1 tok/s | 1,185 tok/s | 75.5 tok/s | [receipt](docs/receipts/vast_rtxa4000_16gb_v1_1_receipt.json) |
| **RTX 3090 (24 GB)** | **108.2 tok/s** | **119.3 tok/s** | **121.2 tok/s** | **1,661 tok/s** | **130.6 tok/s** | [receipt](docs/receipts/vast_rtx3090_24gb_v1_1_receipt.json) |
| RTX 4090 (24 GB) | 112.2 tok/s | 134.3 tok/s | 150.7 tok/s | 2,187 tok/s | 167.6 tok/s | [receipt](docs/receipts/vast_rtx4090_24gb_v1_1_receipt.json) |
| RTX 5090 (32 GB) | 122.0 tok/s | 171.4 tok/s | 170.8 tok/s | 1,883 tok/s | 143.3 tok/s | [receipt](docs/receipts/vast_rtx5090_32gb_v1_1_receipt.json) |
| RTX A6000 (48 GB) | 132.1 tok/s | 127.3 tok/s | 136.0 tok/s | 2,044 tok/s | 145.1 tok/s | [receipt](docs/receipts/vast_rtxa6000_48gb_v1_1_receipt.json) |
| **RTX PRO 6000 Max-Q (96 GB)** | — | **266.3 tok/s** *(260.8 cold)* | — | — | **637.4 tok/s** *(8×256 warm)* | [receipt](docs/receipts/pro6000_96gb_resident_speed_receipt.json) |

- **Opt-in Sniper kernels (`--experimental-sniper`, RTX 3090 ABBA [receipt](docs/receipts/rtx3090_v2_sniper_abba_receipt.json)):**
  - *Lookahead only:* **+7.4%** diverse 4K prefill (`1,702 -> 1,828 tok/s`), **+1.4%** warm decode (`109.8 -> 111.4 tok/s`), unchanged sampled peak (`21,390 MiB`), **4/4 exact token match** vs repeated control.
  - *All Sniper strikes combined:* **+5.3%** diverse 4K prefill (`1,702 -> 1,791 tok/s`), **+2.6%** warm decode (`109.8 -> 112.7 tok/s`), `+30 MiB` sampled peak (`21,420 MiB`), **4/4 exact token match**.
  - *Experimental `ngram-mod,draft-mtp` coding arm (depth 8):* reached **157.8 tok/s** warm on short code, but diverged from MTP-2 at output token 52 and is kept separate from bit-exact claims until fixed.
- **External published references (different prompts, contexts, artifacts, and hosts — not controlled head-to-head runs):** For independent published Mistral 5 Nano numbers on custom MXFP4/12-bit artifacts, see [`iamwavecut/ninfer-all/docs/mistral5.md@a3c9605c`](https://github.com/iamwavecut/ninfer-all/blob/a3c9605c49be49415be086f410b85dee2d862668/docs/mistral5.md#measurements) (4K document / 128 out: `79.5` on 3090, `101.5` on 4090, `171.4` on 5090, `275.4` on 600W PRO 6000 WS; no-draft 4K prefill `2,610 tok/s` on 3090).

## Controlled Same-Host Speedups

![Controlled Same-Host Speedups — RTX 3090 Matrix and Qwen4-35B A4000](docs/visuals_v2/card2_v2_multimodel_and_arch.png)

### 1. NemoChonk 95B on RTX 3090 (Windows 11, same machine, same weights, 3-run medians)

From [rtx3090_v2_release_matrix_receipt.json](docs/receipts/rtx3090_v2_release_matrix_receipt.json) (`Q8_0-MXFP4`, 128 output tokens, prompt cache off):

| Context / Input Tokens | Stock `llama.cpp` (Prefill / Decode) | `chonk` v1 (Prefill / Decode) | `chonk` v1.1 (Prefill / Decode) | v1 -> v1.1 Prefill | v1.1 vs Stock Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K / 3,806 | 764.3 / 37.2 tok/s | 424.4 / 90.2 tok/s | **1,532.8 / 91.3 tok/s** | **3.61×** | **2.45×** |
| 16K / 16,128 | 864.9 / 34.8 tok/s | 392.1 / 72.4 tok/s | **1,638.5 / 79.4 tok/s** | **4.18×** | **2.28×** |
| 32K / 32,512 | 852.2 / 35.1 tok/s | 412.5 / 67.6 tok/s | **1,625.4 / 79.3 tok/s** | **3.94×** | **2.26×** |

### 2. Qwen4-35B-A3B on RTX A4000 16 GB (same host, `Q4_K_M` + MTP-2, 16K context)

Pinned upstream `llama.cpp` (`80ca635e`) already includes `--moe-cache-fit`, so we report **all four configurations** honestly ([A4000 A/B receipt](docs/receipts/vast_qwen4_35b_a3b_a4000_ab_receipt.json)):

| Engine Configuration | Cold Decode | Warm Decode | vs `-cmoe` | vs Fitted Stock | Parity vs Fitted Stock |
| --- | ---: | ---: | ---: | ---: | --- |
| Stock `llama.cpp` (`-cmoe`) | 23.2 tok/s | 30.1 tok/s | 1.00× | — | — |
| Stock manual split (`-ot`) | 42.9 tok/s | 50.4 tok/s | 1.68× | — | — |
| Stock `--moe-cache-fit` | 111.5 tok/s | 125.4 tok/s | 4.17× | 1.00× | Baseline |
| **`chonk.cpp` (prefetch off)** | **115.9 tok/s** | **131.9 tok/s** | **4.39×** | **+5.2%** | **6/6 exact tokens** |

On the revised broadening patch ([parity v2 receipt](docs/receipts/qwen4_35b_a3b_a4000_parity_v2_receipt.json)), both prefetch-off (`133.8 tok/s`, `+2.0%` vs `131.2` fitted stock) and prefetch-on (`133.0 tok/s`, `+1.4%`, `7,895` / `9,044` prefetches issued) passed **6/6 exact token parity** against their matched fitted-stock modes; generalized prefetch remains off by default outside NemoChonk (`--experimental-prefetch` to opt in).

## Quality and Fidelity

![Task Quality and WikiText-2 Quantization Fidelity](docs/visuals_v2/card3_v2_quality_and_kld.png)

Task evaluations measure model capability on `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4` (96 GB PRO 6000 systems); WikiText-2 perplexity and KL divergence measure paired quantization fidelity on RTX 3090 (`32 × 512` tokens) against `BF16-MXFP4`:

| Evaluation | Result | Details | Receipt |
| --- | ---: | --- | --- |
| **LiveCodeBench v6** (`test6.jsonl`, 175) | **89.1% (156/175)** | Easy 43/43, Med 49/52, Hard 64/80 · isolated Docker · Colab G4 | [receipt](docs/receipts/stage3_lcb_v6_colab_g4_receipt.json) |
| **GPQA Diamond** (198) | **82.3% (163/198)** | 16,384 token cap (22 truncated) · 92.6% (163/176) on natural stops | [receipt](docs/receipts/stage3_gpqa_diamond_pro6000_receipt.json) |
| **WikiText-2 `Q8_0-MXFP4` vs `BF16-MXFP4`** | **5.746 vs 5.736 PPL** | `+0.17%` · **0.00211 mean KLD** · **98.1% same top token** | [receipt](docs/receipts/rtx3090_v2_dual_kld_receipt.json) |
| **WikiText-2 `Q6_K-MXFP4` vs `BF16-MXFP4`** | **5.751 vs 5.736 PPL** | `+0.26%` · **0.00475 mean KLD** · **96.9% same top token** | [receipt](docs/receipts/rtx3090_v2_dual_kld_receipt.json) |

## Concurrent 8-User Serving

![8-User Concurrent Serving — Wall-Clock Aggregate and Per-User Throughput](docs/visuals_v2/card4_v2_multiuser_serving.png)

- **PRO 6000 Max-Q (96 GB resident, 8 × 256 tokens, drafting active):** `581.1 tok/s` cold wave (`72.6 tok/s/user`) -> **`637.4 tok/s`** warm wave (`79.7 tok/s/user`), `0` CUDA graph reallocations ([receipt](docs/receipts/pro6000_96gb_resident_speed_receipt.json)).
- **6-GPU Linux v1.1 offloaded sweep (8 × 128 tokens, MTP-2 ON):** `23.5` (3060) to `167.6 tok/s` (4090, `20.9 tok/s/user`); `130.6 tok/s` on RTX 3090 (`16.3 tok/s/user`).
- **Separate historical Windows RTX 3090 run (8 × 128 tokens, no drafts):** **`209.1 tok/s`** wall clock (`26.1 tok/s/user`, [receipt](docs/receipts/rtx3090_arm_e_100tps_finisher_receipt.json)).

## Where `chonk.cpp` Shines (and Research Roadmap)

- **Measured sparse MoE sweet spot (`NemoChonk-Nano-95B` and `Qwen4-35B-A3B`):** Dynamic GPU expert caching, overlapped PCIe prefetch, selective prefill streaming, compact GDP3 rollback, and MTP-2 GPU argmax turn PCIe-offloaded MoE inference into usable single-GPU speed (18–132 tok/s diverse 4K across 12–48 GB GPUs; 266 tok/s resident on 96 GB).
- **Dense models:** Run through the standard `llama.cpp` execution path, but dense models activate 100% of weights per token so expert caching cannot skip spilled layers.
- **Road to `v2.0` (180–200+ tok/s coding research target on RTX 3090):** See the roofline physics analysis and 4-strike plan in [docs/V2_ROAD_TO_200TPS_SPEC.md](docs/V2_ROAD_TO_200TPS_SPEC.md).

## Patch Stack, Historical Demo & Upstream PR Queue

All three patches apply cleanly in order to pinned `llama.cpp` commit `80ca635e13fe0baadbb82861e5937b0400ce7ba2`:
1. [release_bundle/chonk-v1.1.patch](release_bundle/chonk-v1.1.patch) — v1 + selective expert prefill streaming, CUDA graph caching, GPU greedy argmax.
2. [patches/chonk-v2-broadening.patch](patches/chonk-v2-broadening.patch) — generalized MoE prefetch (`LLAMA_CHONK_MOE_PREFETCH`) with `between_passes` ordering fix.
3. [patches/chonk-v2-sniper-strikes.patch](patches/chonk-v2-sniper-strikes.patch) — configurable CUDA graph slot cap (up to 128), overlapped selective prefill lookahead, and per-tensor split-join.

<details>
<summary>Historical v1 RTX 3090 terminal demo (GIF) & upstream PR queue</summary>

*Historical v1 capture (`100.8 tok/s` sustained over 768 output tokens after 4,123 prompt tokens; `107.7 tok/s` 3-second peak — [trace](release_bundle/viral_kit/demo_capture_trace.json)):*

![Historical v1 RTX 3090 terminal demo](release_bundle/viral_kit/nemochonk_3090_108tps_demo.gif)

**Upstream PR queue ([audit](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md)):**

| Patch | Change | Status | Link |
| --- | --- | --- | --- |
| [llama.cpp 01](release_bundle/upstream_prs/01_llamacpp_cuda_lightning_indexer_fp32_tile/PR_BODY.md) | Preserve key precision in 4-head CUDA lightning indexer | Open upstream | [#35101](https://github.com/ggml-org/llama.cpp/pull/35101) |
| [llama.cpp 03](release_bundle/upstream_prs/03_llamacpp_cuda_moe_cache_fill_streaming/PR_BODY.md) | Stream MoE cache fills with `__ldcs` and skip hit-only layers | Ready (1-at-a-time) | [audit](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md) |
| [llama.cpp 04](release_bundle/upstream_prs/04_llamacpp_nemochonk_shortcut_moe_overlap/PR_BODY.md) | Overlap NemoChonk shortcut MoE cache fills with mixer/shared FFN | Ready (1-at-a-time) | [audit](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md) |
| [llama.cpp 05](release_bundle/upstream_prs/05_llamacpp_gdp3_native_op/PR_BODY.md) | Native rectangular `GATED_DELTA_PRODUCT` op & 24 MiB compact state | Ready (1-at-a-time) | [audit](release_bundle/upstream_prs/UPSTREAM_PR_AUDIT.md) |
| [llama.cpp 06](release_bundle/upstream_prs/06_llamacpp_gdp3_compact_rollback/PR_BODY.md) | Multi-slot snapshot retention for compact GDP3 rollback | Stacked on 05 | [PR body](release_bundle/upstream_prs/06_llamacpp_gdp3_compact_rollback/PR_BODY.md) |

</details>
