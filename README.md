# chonk.cpp

CUDA extensions for running sparse mixture-of-experts models with `llama.cpp` when the weights exceed GPU memory.

On an RTX 3090 with 24 GB of VRAM, `chonk.cpp` decodes `NemoChonk-Nano-95B-A7B` (`49.7 GiB` on disk) at **108.2 tokens/s** on diverse 4,096-token prose prompts and **119.3 tokens/s** on warm short-code prompts.

The runtime caches frequently used experts in VRAM, overlaps PCIe expert fills with computation, and uses speculative decoding (`MTP-2`) with compact recurrent-state rollback.

[Installation](#installation) | [Vision](#vision-mmproj) | [Hardware Requirements](#hardware-requirements) | [Single-GPU Benchmarks](#single-gpu-benchmarks) | [Controlled Speedups](#controlled-same-host-speedups) | [Quality & Fidelity](#quality-and-fidelity) | [Concurrent Serving](#concurrent-serving) | [FAQ](#faq-and-troubleshooting) | [Linux Source Build](docs/LINUX.md)

![Single-GPU Scaling across 12 GB to 96 GB GPUs](docs/visuals_v2/card1_v2_multigpu_scaling.png)

## Installation

Prebuilt CUDA 12.8 and Vulkan binaries with `SHA256SUMS.txt` verification and staged upgrade rollback (portable x86-64 AVX2+FMA CPU baseline without host-only GFNI or AVX-512 instructions; Python 3 and model weights are separate prerequisites; latest release: [`v1.2.2`](https://github.com/V3sr/chonk.cpp/releases/tag/v1.2.2)):

**Linux:**
```bash
curl -fsSL https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.ps1 | iex
```

**Run with `chonk_launch.py`** (auto-detects GPU VRAM tier, OS headroom, CPU cores, and GGUF architecture):
```bash
chonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
      --draft /path/to/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf
```

- **Weights:** [NemoChonk-Nano-95B Q8_0-MXFP4 + MTP-2 draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF) (`49.72 GiB` target, `1.80 GiB` draft).
- **Linux source build:** `./scripts/build_linux_cuda.sh --v1.2` (see [docs/LINUX.md](docs/LINUX.md)).
- **Google Colab G4 (96 GB RTX PRO 6000):** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/V3sr/chonk.cpp/blob/main/release_bundle/colab_g4_nemochonk_nano.ipynb) ([setup notes](release_bundle/COLAB_G4_GUIDE.md))

## Vision (`--mmproj`)

`chonk.cpp` bundles upstream `llama.cpp` `mtmd` multimodal support (including Pixtral vision for `NemoChonk-Nano-95B`). Download a matching multimodal projector file and pass `--mmproj`:

- **Recommended for 12-24 GB GPUs:** [`mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) (`1.83 GB` / `1.70 GiB`)
- **Full precision:** [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-BF16.gguf) (`3.38 GB` / `3.14 GiB`)

**With `chonk_launch.py`:**
```bash
chonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
      --draft /path/to/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf \
      --mmproj /path/to/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
      --no-mmproj-offload
```

**Direct `llama-server`:**
```bash
llama-server -m /path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
             --mmproj /path/to/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
             --no-mmproj-offload -cmoe --moe-cache-fit
```

On GPUs with 24 GB VRAM or less, keep `--no-mmproj-offload` enabled so the vision encoder runs on CPU instead of consuming `1.7-3.1 GiB` of VRAM that would otherwise hold cached MoE experts.

## Hardware Requirements

| GPU VRAM Tier | Execution Mode | Recommended Host RAM | Notes |
| --- | --- | --- | --- |
| **12 GB** (RTX 3060) | GPU expert cache + host RAM offload | 64 GB+ | 8K context |
| **16 GB** (RTX A4000) | GPU expert cache + host RAM offload | 64 GB+ | 16K context |
| **24 GB** (RTX 3090 / 4090) | GPU expert cache + host RAM offload | 64 GB+ | 16K–32K context |
| **32 GB** (RTX 5090) | GPU expert cache + host RAM offload | 64 GB+ | 16K–32K context |
| **48 GB** (RTX A6000) | GPU expert cache + host RAM offload | 64 GB+ | 16K–32K context |
| **96 GB** (RTX PRO 6000 Max-Q) | Fully VRAM-resident | 32 GB+ | Full model in VRAM |

## Single-GPU Benchmarks

Measured on `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4` + `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp` (`q8_0` KV cache, `--temp 0 --seed 35028`). The six PCIe-offloaded Linux runs used commit `72aae5a0` (`v1.1`, 8K context on 12 GB, 16K context on 16–48 GB, separate cloud hosts with 252–1,008 GiB host RAM):

| GPU (VRAM) | Diverse 4K Decode | Warm Short Code | Repeated 4K Decode | Diverse 4K Prefill | Receipt |
| --- | ---: | ---: | ---: | ---: | --- |
| RTX 3060 (12 GB) | 18.3 tok/s | 19.2 tok/s | 21.0 tok/s | 389 tok/s | [receipt](docs/receipts/vast_rtx3060_12gb_v1_1_receipt.json) |
| RTX A4000 (16 GB) | 54.4 tok/s | 64.3 tok/s | 67.1 tok/s | 1,185 tok/s | [receipt](docs/receipts/vast_rtxa4000_16gb_v1_1_receipt.json) |
| **RTX 3090 (24 GB)** | **108.2 tok/s** | **119.3 tok/s** | **121.2 tok/s** | **1,661 tok/s** | [receipt](docs/receipts/vast_rtx3090_24gb_v1_1_receipt.json) |
| RTX 4090 (24 GB) | 112.2 tok/s | 134.3 tok/s | 150.7 tok/s | 2,187 tok/s | [receipt](docs/receipts/vast_rtx4090_24gb_v1_1_receipt.json) |
| RTX 5090 (32 GB) | 122.0 tok/s | 171.4 tok/s | 170.8 tok/s | 1,883 tok/s | [receipt](docs/receipts/vast_rtx5090_32gb_v1_1_receipt.json) |
| RTX A6000 (48 GB) | 132.1 tok/s | 127.3 tok/s | 136.0 tok/s | 2,044 tok/s | [receipt](docs/receipts/vast_rtxa6000_48gb_v1_1_receipt.json) |
| **RTX PRO 6000 Max-Q (96 GB)** | — | **266.3 tok/s** *(260.8 cold)* | — | — | [receipt](docs/receipts/pro6000_96gb_resident_speed_receipt.json) |

## Controlled Same-Host Speedups

![Controlled Same-Host Speedups — RTX 3090 Matrix and Qwen4-35B A4000](docs/visuals_v2/card2_v2_multimodel_and_arch.png)

### 1. NemoChonk 95B on RTX 3090 (Windows 11, same machine & weights, 3-run medians)

From [rtx3090_v2_release_matrix_receipt.json](docs/receipts/rtx3090_v2_release_matrix_receipt.json) (`Q8_0-MXFP4`, 128 output tokens, prompt cache off):

| Context / Input Tokens | Stock `llama.cpp` (Prefill / Decode) | `chonk` v1 (Prefill / Decode) | `chonk` v1.1 (Prefill / Decode) | v1 → v1.1 Prefill | v1.1 vs Stock Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K / 3,806 | 764.3 / 37.2 tok/s | 424.4 / 90.2 tok/s | **1,532.8 / 91.3 tok/s** | **3.61×** | **2.45×** |
| 16K / 16,128 | 864.9 / 34.8 tok/s | 392.1 / 72.4 tok/s | **1,638.5 / 79.4 tok/s** | **4.18×** | **2.28×** |
| 32K / 32,512 | 852.2 / 35.1 tok/s | 412.5 / 67.6 tok/s | **1,625.4 / 79.3 tok/s** | **3.94×** | **2.26×** |

### 2. Qwen4-35B-A3B on RTX A4000 16 GB (same host, `Q4_K_M` + MTP-2, 16K context)

Pinned upstream `llama.cpp` (`80ca635e`) includes `--moe-cache-fit`. All four configurations on the same host ([A4000 A/B receipt](docs/receipts/vast_qwen4_35b_a3b_a4000_ab_receipt.json)):

| Configuration | Cold Decode | Warm Decode | vs `-cmoe` | vs Fitted Stock | Token Parity vs Fitted Stock |
| --- | ---: | ---: | ---: | ---: | --- |
| **`chonk.cpp` (prefetch off)** | **115.9 tok/s** | **131.9 tok/s** | **4.39×** | **+5.2%** | **6/6 exact tokens** |
| Stock `--moe-cache-fit` | 111.5 tok/s | 125.4 tok/s | 4.17× | 1.00× | Baseline |
| Stock manual split (`-ot`) | 42.9 tok/s | 50.4 tok/s | 1.68× | — | — |
| Stock `llama.cpp` (`-cmoe`) | 23.2 tok/s | 30.1 tok/s | 1.00× | — | — |

With generalized prefetch enabled (`LLAMA_CHONK_MOE_PREFETCH=1`), a follow-up A4000 verification reached **137.4 tok/s** warm with **6/6 exact token parity** across both drafting and non-drafting runs ([parity receipt](docs/receipts/qwen4_35b_a3b_a4000_parity_v2_receipt.json)). Prefetch remains opt-in outside NemoChonk by default (`--experimental-prefetch`).

## Quality and Fidelity

![Quality & Fidelity — LiveCodeBench v6, GPQA Diamond, WikiText-2 KLD](docs/visuals_v2/card3_v2_quality_and_kld.png)

- **LiveCodeBench v6** (`175` coding problems, PRO 6000, `32K` context): **89.1%** (`156/175` passed; [receipt](docs/receipts/stage3_lcb_v6_colab_g4_receipt.json))
- **GPQA Diamond** (`198` graduate science questions, PRO 6000, `16K` cap): **82.3%** (`163/198`, including 22 answers truncated at the 16K cap; [receipt](docs/receipts/stage3_gpqa_diamond_pro6000_receipt.json))
- **WikiText-2 Fidelity** (RTX 3090 vs `BF16-MXFP4` reference, [dual KLD receipt](docs/receipts/rtx3090_v2_dual_kld_receipt.json)):
  - `BF16-MXFP4` reference: `5.736` PPL
  - `Q8_0-MXFP4`: `5.746` PPL (`+0.17%`), **`0.00211`** mean KLD, `98.1%` same top-1
  - `Q6_K-MXFP4`: `5.751` PPL (`+0.26%`), **`0.00475`** mean KLD, `96.9%` same top-1

## Concurrent Serving

![RTX 3090 Concurrent Serving — 1 to 8 Requests](docs/visuals_v2/card4_v2_multiuser_serving.png)

On a single 24 GB RTX 3090 running `NemoChonk-Nano-95B` (`Q8_0-MXFP4`, 128 output tokens per request), concurrent batching amortizes PCIe expert transfers from `161.5 MiB/tok` down to `47.8 MiB/tok` ([receipt](docs/receipts/rtx3090_arm_e_100tps_finisher_receipt.json)):

| Concurrent Requests | Wall-Clock Aggregate | Cache Hit Rate | PCIe Traffic |
| ---: | ---: | ---: | ---: |
| 1 | 51.7 tok/s | 80.4% | 161.5 MiB/tok |
| 2 | 79.4 tok/s | 83.3% | 119.4 MiB/tok |
| 4 | 136.0 tok/s | 87.3% | 74.7 MiB/tok |
| **8** | **209.1 tok/s** | **87.8%** | **47.8 MiB/tok** |

*(Wall-clock aggregate = total output tokens divided by elapsed time, including prompt processing.)*

## FAQ and Troubleshooting

### Why am I seeing ~40-50 tok/s instead of 91-108 tok/s on a 24 GB GPU?

The `108.2 tok/s` (Linux cloud host) and `91.3 tok/s` (Windows 11 desktop) receipts use [`V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF) (`Q8_0-MXFP4`, `49.72 GiB` target + `1.80 GiB` MTP-2 draft), `16K` context, `-ub 512`, and `q8_0` KV cache. Common causes of lower throughput on 24 GB GPUs:

1. **Heavier dense quant:** `UD-Q8_K_XL` keeps roughly `9.5 GiB` of dense weights in VRAM compared to `Q8_0-MXFP4`, leaving far less VRAM for the GPU MoE expert cache. When the expert cache drops below 25% of MoE weights, PCIe miss traffic dominates decode.
2. **Large micro-batch (`-ub 4096`):** Raising `-ub` to `4096` reserves roughly `3.8 GiB` of VRAM for compute buffers on a 24 GB card, directly shrinking the MoE cache. Use `-ub 512` (the `chonk_launch.py` default) unless you have 32 GB+ VRAM.
3. **Host RAM and PCIe width:** `NemoChonk-Nano-95B` requires at least `64 GB` of host RAM so cold experts stay resident in RAM instead of paging to disk. PCIe lane width (x16 vs x8 or x4) also directly scales cold expert transfer speed.
4. **Windows vs Linux host overhead:** On the same RTX 3090 desktop, Windows 11 WDDM measures `91.3 tok/s` (4K decode, 3-run median) compared to `108.2 tok/s` on a dedicated Linux cloud host with `252-1,008 GiB` RAM.

### What is the `pattern ^ses` log message on startup?

The `pattern ^ses` tokenizer regex warning comes from pinned upstream `llama.cpp` (`b13511` / `80ca635e`) and is harmless during inference.

### Why did `v1.2.0` throw `SIGILL` on older CPUs?

Early `v1.2.0` prebuilt Linux archives leaked host GFNI (`vgf2p8affineqb`) instructions into `libggml-cpu`. Starting with `v1.2.1`/`v1.2.2`, all prebuilt Linux and Windows release archives compile with `-DGGML_NATIVE=OFF` targeting portable x86-64 AVX2+FMA, and CI runs `scripts/verify_linux_bundle_isa.py` to fail closed if any GFNI or AVX-512 instruction appears.

## Implementation

[Standalone C++ and CUDA sources](csrc/) cover expert caching, graph selection, GDP3 snapshots and greedy decoding.
Build [the host tests](csrc/chonk_selftest.cpp) with a C++17 compiler. They run without model weights or a GPU.

`chonk.cpp` builds on pinned upstream `llama.cpp` (`80ca635e13fe0baadbb82861e5937b0400ce7ba2`) with three modular patches:

1. **Core MoE Cache & Overlap** (`release_bundle/chonk-v1.1.patch`): router-ahead PCIe expert prefetch overlapped with mixer/shared FFN computation, selective/borrowed prefill streaming, and compact `24 MiB` GDP3 recurrent-state rollback for MTP-2.
2. **Multi-Model Prefetch** (`patches/chonk-v2-broadening.patch`): extends deferred expert prefetch (`LLAMA_CHONK_MOE_PREFETCH`) beyond NemoChonk.
3. **CUDA Cache Overlap & Lookahead** (`patches/chonk-v2-sniper-strikes.patch`): opt-in per-bank split-join synchronization, prefill lookahead prestaging, and CUDA graph cache sizing (`--experimental-sniper`).

Dense models remain unaffected; all optimizations activate automatically on sparse MoE architectures when weights exceed VRAM.

<details>
<summary>Recorded v1 terminal trace replay (1.0× real-time, RTX 3090)</summary>

<p align="center">
  <img src="docs/visuals_v2/chonk_3090_realtime_trace.gif" alt="RTX 3090 real-time decode trace replay (100.78 tok/s over 768 tokens)" width="540" />
</p>

Recorded from [docs/traces/demo_capture_trace.json](docs/traces/demo_capture_trace.json) (`chonk.cpp` v1 on Windows RTX 3090, `768` output tokens in `7.61s` = `100.78 tok/s` eval, prefill `10.21s` / `4,123` tokens omitted). Reproducible via `python scripts/render_realtime_trace_video.py`.

</details>

## License

MIT (matching upstream `llama.cpp`).
