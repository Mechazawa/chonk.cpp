> HOLD / MEASURED REVIEW / DO NOT PUBLISH

# chonk.cpp v2.0

[Install](#install) | [Vision](#vision) | [Hardware & GPU Tiers](#choose-a-gpu) | [Multi-User](#same-workload-on-all-three-gpus) | [Single-Request](#nemochonk-single-request-decode) | [v1.1 -> v2.0](#from-v11-to-v20) | [Model Downloads](#model-downloads-hugging-face) | [Quality & Fidelity](#file-choice-and-fidelity) | [Qwen4](#qwen4-35b-a3b-on-a-24-gb-rtx-3090) | [FAQ](#faq-and-troubleshooting) | [Implementation](#implementation) | [Reproduce](#reproduce-the-runs)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_hero_dark.svg">
  <img src="docs/visuals_v2/chonk_v2_hero_light.svg" alt="NemoChonk 95B aggregate output rates on three GPUs">
</picture>

NemoChonk 95B at `-np 32`, one GPU per run

**RTX 5090 733.5 / RTX 4090 443.8 / RTX 3090 431.8 generated tok/s over wall time.**

30 input / 128 output tokens, no draft, 512 ctx/slot at C32. Each request used a numbered copy of one Python task on Linux with Q8_0-MXFP4 at temperature 0. We forced the output length and streamed one batch per setting. Only the 5090 ran a 64-output warmup wave first at each setting.

At 32 concurrent requests, we divided 4,096 generated tokens by wall time including prefill. Across three GPUs, 189/189 requests completed in 18/18 batches. The p95 measures client completion time within each batch. We did not grade these answers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card4_multiuser_scaling_dark.png">
  <img src="docs/charts_v2/card4_multiuser_scaling_light.png" width="1200" alt="Concurrent batch throughput">
</picture>

| RTX | C32 output tok/s | p95 at C8 | p95 at C16 | p95 at C32 |
| - | - | - | - | - |
| 5090 | 733.52 | 2.19 s | 3.11 s | 5.57 s |
| 4090 | 443.76 | 5.46 s | 6.07 s | 9.19 s |
| 3090 | 431.81 | 4.76 s | 6.52 s | 9.48 s |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_terminal_demo_dark.svg">
  <img src="docs/visuals_v2/chonk_v2_terminal_demo_light.svg" alt="32 of 32 requests completed with the target alone, 30 in and 128 out">
</picture>

## Same workload on all three GPUs

Aggregate output tok/s including prefill. One numbered Python task, 30 input / 128 output tokens, no draft. At C32 each slot had 512 tokens of context. Only the 5090 ran a 64-output warmup wave.

| RTX | -np 1 | -np 2 | -np 4 | -np 8 | -np 16 | -np 32 |
| - | - | - | - | - | - | - |
| 5090 | 118.89 | 191.57 | 276.66 | 467.10 | 656.16 | 733.52 |
| 4090 | 60.94 | 87.55 | 140.78 | 186.89 | 336.33 | 443.76 |
| 3090 | 56.74 | 90.49 | 136.26 | 215.21 | 313.61 | 431.81 |

At eight requests, the 16 GB A4000 delivered 103.93 tok/s and the 12 GB 3060 delivered 33.93 tok/s. These two batches are outside the 18-wave comparison.

### Eight Python modules on a Windows RTX 3090

In Slot #53, eight concurrent requests used Q6_K-MXFP4 with no draft at temperature 0. After startup and warmup, generation took 22.505 s for 1,718 output tokens (76.34 tok/s aggregate). All 8/8 modules passed syntax checks and two harness assertions each within 22.552 s, including testing.

The [examples/chonk_swarm_demo.py](https://github.com/V3sr/chonk.cpp/blob/v2.0.0/examples/chonk_swarm_demo.py) client runs generated Python. **It is not a sandbox.** Use a disposable environment with resource limits, no secrets and no important files. The client used `--agents 8 --max-tokens 640 --timeout 180` with a warmed server configured separately for `-np 8 -c 16384`.

### What Strata measured

The two teams ran different workloads. We did not run a matched head-to-head test. Rates are in tok/s. PP32K counts prompt tokens. C32 counts generated tokens across 32 requests, including prefill time.

| Engine | Workload | RTX 5090 | RTX 4090 | RTX 3090 |
| - | - | - | - | - |
| chonk.cpp | Diverse 4K | 409.8 | 165.9 | 161.7 |
| chonk.cpp | Code Edit 2 | 678.6 | 245.8 | 244.1 |
| chonk.cpp | Immediate repeat | 541.7 | 244.6 | 243.6 |
| chonk.cpp | Concurrent C32 (aggregate) | 733.5 | 443.8 | 431.8 |
| chonk.cpp | PP32K | 3,852 | 2,565 | 2,081 |
| Strata | Ultra DMTP-5 | 326.5 | 139.5 | 119.7 |
| Strata | Compact DMTP-5 | 367.8 | 210.3 | 146.6 |
| Strata | Controller limit (requests) | 1 | 1 | 1 |
| Strata | Ultra PP32K | 10,116 | 7,350 | 3,178 |

We used the public `Q8_0-MXFP4` GGUF on `2f2ac13`. Code Edit 2 matched the greedy control on 512/512 tokens on each card. Across all five GPUs, W31 matched 11/20 complete sequences.

[Strata 0.2.36](https://github.com/Niko1221/Strata/releases/tag/v0.2.36) used a different writing prompt, 128K context and Ultra or Compact `.strata` packs. **Strata leads on published PP32K** on all three GPUs. On the 5090, Ultra reported 10,116.3 prompt tok/s and we measured 3,852.05.

Both engines publish MIT code. Strata's NemoChonk controller sets `PARALLEL_MAX = 1` at `nemochonk_family.py:89` in [0.2.36](https://github.com/Niko1221/Strata/blob/v0.2.36/terminal/strata_control/nemochonk_family.py#L89) and [0.2.36.1](https://github.com/Niko1221/Strata/blob/v0.2.36.1/terminal/strata_control/nemochonk_family.py#L89). Strata's source tree includes separate GGUF code. We did not measure Strata batch throughput. Upstream llama.cpp also supports expert caching and parallel serving.

Strata Compact measured 0.0669 mean KL against BF16 in [0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) and 0.0418 against the original model in the [pack card](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata). Our Compact test used Q6_K-MXFP4. Different references and samples mean these figures cannot rank the files.

## From v1.1 to v2.0

The v2.0 runs recorded faster repeats on all three GPUs and slower first passes on the 4090 and 3090. The first three rates measure single-request decode. C8 and C32 count aggregate output over wall time, including prefill. All rates are in tok/s.

| RTX | Version | First pass | Immediate repeat | Diverse 4K | C8 | C32 |
| - | - | - | - | - | - | - |
| 5090 | [v1.1](docs/receipts/vast_rtx5090_32gb_v1_1_receipt.json) | 94.9 | 171.4 | 122.0 | 143.3 | n/a |
| 5090 | v2.0 | 183.0 | 541.7 | 409.8 | 467.1 | 733.5 |
| 4090 | [v1.1](docs/receipts/vast_rtx4090_24gb_v1_1_receipt.json) | 113.1 | 134.3 | 112.2 | 167.6 | n/a |
| 4090 | v2.0 | 83.5 | 244.6 | 165.9 | 186.9 | 443.8 |
| 3090 | [v1.1](docs/receipts/vast_rtx3090_24gb_v1_1_receipt.json) | 97.5 | 119.3 | 108.2 | 130.6 | n/a |
| 3090 | v2.0 | 74.1 | 243.6 | 161.7 | 215.2 | 431.8 |

Both Linux runs used 41 input and 256 output tokens for short code. Hosts and settings differed. The v1.1 C8 prompts had 45 input tokens each. The v2.0 (`2f2ac13`) batches used a numbered Python task with 30 input tokens per request and no draft. Both generated 128 tokens per request. The v1.1 receipts stop at C8.

- A [separate RTX 3090 run](docs/receipts/rtx3090_arm_e_100tps_finisher_receipt.json) reached 209.1 tok/s at C8. The table uses the Linux suite common to all three cards.
- On the [same Windows RTX 3090](docs/receipts/rtx3090_v2_release_matrix_receipt.json), stock `llama.cpp` decoded at 37.2 tok/s and v1.1 (the archive's `chonk_v2_q8` entry) at 91.3 tok/s. These are three-run medians with Q8_0-MXFP4, 4K context, 3,806 input and 128 output tokens.

## Choose a GPU

NemoChonk keeps most experts in host memory. The GPU caches the experts it uses most and fetches others over PCIe. The single-request CUDA tests used Q8_0-MXFP4 and an MTP draft. Together the files occupy 55,311,424,992 bytes, 51.51 GiB. Host RAM is installed capacity. Peak VRAM covers the short code test.

| GPU | Host RAM (GiB) | Context | Peak VRAM (MiB) | Draft | Backend |
| - | - | - | - | - | - |
| RTX 3060 12 GB | 251.73 | 8192 | 10019 | MTP | CUDA |
| RTX A4000 16 GB | 2003.89 | 16384 | 12967 | MTP | CUDA |
| RTX 3090 24 GB | 125.45 | 16384 | 21690 | MTP | CUDA |
| RTX 4090 24 GB | 503.52 | 16384 | 21696 | MTP | CUDA |
| RTX 5090 32 GB | 251.41 | 16384 | 30174 | MTP | CUDA |

The RTX A4000 reported 15,352 MiB of total VRAM. The 16 GB label names the product tier.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_arch_dark.svg">
  <img src="docs/visuals_v2/chonk_v2_arch_light.svg" alt="Expert requests share transfers from host RAM to the GPU cache">
</picture>

## Install

Once the v2.0.0 tag and archives are available, use a system with AVX2, FMA, F16C and BMI2, 64-bit Python 3.10 or newer and a compatible NVIDIA driver. Check that the [release](https://github.com/V3sr/chonk.cpp/releases) is v2.0.0. Download and review the installer for your OS from that tag. The installer checks the archive against `SHA256SUMS.txt`.

[Windows PowerShell installer](https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.0.0/scripts/install.ps1)

```powershell
powershell -NoProfile -File install.ps1 -Version v2.0.0 -Backend cuda
```

[Linux Bash installer](https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.0.0/scripts/install.sh)

```bash
bash install.sh --version v2.0.0 --backend cuda
```

For a Linux CUDA source build, run `bash scripts/build_linux_cuda.sh --v2.0 --portable` from the tagged checkout.

Open a new terminal. Use `Get-Command chonk -All` or `type -a chonk` to check the launcher path. Confirm the version and engine in `BUNDLE_INFO.txt`. Keep weights outside the install directory. Check the [NemoChonk files](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/tree/main) with `Get-FileHash -Algorithm SHA256 *.gguf` or `sha256sum *.gguf`.

[Model downloads and checksums](#model-downloads-hugging-face) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/V3sr/chonk.cpp/blob/main/release_bundle/colab_g4_nemochonk_nano.ipynb) [G4 setup guide](release_bundle/COLAB_G4_GUIDE.md) (RTX PRO 6000, 96 GB)

Start a one-slot smoke test in the folder containing the target and draft.

```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf -c 8192 -np 1
```

Wait for `/health` on the local server to succeed. Send a short prompt. For sampled chat, restart with `--temp 0.8` and set the same temperature in the client. For a greedy control, omit `-md` and its filename and use `--temp 0`. If memory runs short, check available host RAM and VRAM, close other applications and reduce context. The launcher can print a plan with `--dry-run --vram-gib 24`. Server options such as `--moe-cache-fit` belong to `llama-server`.

## Vision

Download the matching Q8_0 projector from [Model Downloads](#model-downloads-hugging-face). Run one server at a time, without a draft. Add `--no-mmproj-offload` to run the image encoder on CPU and leave more VRAM for the model.

**NemoChonk 95B**. Use the public Q8_0 target below or substitute the Q6_K target used in the image check.

```text
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -c 8192 -np 1
```

**Qwen4-35B-A3B**. Set `CHONK_QWEN4_HOST_PLE=1` in the environment. Use the patched server with the first UD-IQ4_XS shard and the Q8_0 embedding file.

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf -c 4096 -np 1
```

Send an image and a text question through the chat completions endpoint. In Slot #53 on a Windows RTX 3090, both servers returned HTTP 200 on `2f2ac13`. We did not grade image accuracy.

## NemoChonk single request decode

We sent the same 41-token Python prompt twice to a running Linux server. Each request generated 256 output tokens with `temp=0`, `cache_prompt=false`, MTP and session n-gram speculation. Decode excludes prefill. Sampled chat at `temp > 0` or a Windows desktop using WDDM can differ.

**W31 matched 11/20 complete pairs** against greedy controls in a separate test. That covers 10/10 code edits and 1/10 short cases. The short parity prompt had 49 input tokens and generated 256 then 512 tokens.

The 4K decode columns show medians of three passes over each text, with 128 output tokens per pass. PP measures prompt processing with one output. PP32K used a 33,792-token context. All rates are in tok/s.

| RTX | First pass | Immediate repeat | Diverse 4K | Repeated 4K | PP4K | PP32K |
| - | - | - | - | - | - | - |
| 5090 | 182.95 | 541.68 | 409.83 | 517.93 | 2,879 | 3,852 |
| 4090 | 83.50 | 244.59 | 165.85 | 291.45 | 1,652 | 2,565 |
| 3090 | 74.07 | 243.57 | 161.73 | 268.26 | 1,128 | 2,081 |
| A4000 | 40.34 | 67.29 | 52.30 | 55.18 | 1,175 | 1,198 |
| 3060 | 14.94 | 28.11 | 19.95 | 20.34 | 374 | 384 |

Two experimental RTX 5090 prefill runs exceeded the 30,559 MiB profile cap. This table uses the standard configuration.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card2_multigpu_nemochonk_dark.png">
  <img src="docs/charts_v2/card2_multigpu_nemochonk_light.png" width="1200" alt="First pass and immediate repeat of one Python prompt">
</picture>

## Model Downloads (Hugging Face)

[V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/tree/main) had 65.9k+ downloads on Dec 21, 2026. Start with Q8_0 and the MTP draft. We could not verify public access to the staged NemoChonk files or the staged companions in `V3sr/Qwen4-35B-A3B-chonk-GGUF`.

The `<= 0.050` mean KLD cutoff applies to the evaluated text packs and companions. Projectors use image checks. Upstream bodies are separate downloads. The UD-IQ4_XS body measured 0.160167 and is excluded from the companion pack.

| Model | File or source | Size | Use or mean KLD |
| - | - | - | - |
| NemoChonk | [`Q8_0-MXFP4`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) | 53.38 GB | Speed tables. 0.00211 vs BF16-MXFP4 |
| NemoChonk | `Q6_K-MXFP4` (staged) | 52.19 GB | 0.00475 vs BF16-MXFP4. 0.001809 vs stock over 572 chunks |
| NemoChonk | `DualBank-H128-IQ3_S-im256` (staged) | 42.38 GiB | 0.030447 vs Q6_K-MXFP4. Set `CHONK_DUALBANK_ENABLE=1` |
| NemoChonk | [`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) | 1.80 GiB | Optional MTP draft |
| NemoChonk | [ggml-org Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) | 1.83 GB | Vision |
| Qwen4 | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) `UD-IQ4_XS`, `UD-Q4_K_M`, `Q8_0` | Varies | Speed tests used UD-IQ4_XS shard 1. [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) lists plain `Q4_K_M`. |
| Qwen4 | `dflash2-Qwen4-35B-A3B-Q4_K_M.gguf` | 229 MiB | Staged DFlash-2 draft for text |
| Qwen4 | `Qwen4-35B-A3B-engram-Q8_0.gguf_file` | 20.27 GiB | Staged host embedding table. Keep the extension. |
| Qwen4 | [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) | 586 MiB | ggml-org vision projector |
| Qwen4 | `adapters/qwen4_astra_wsp_v4.gguf` | 489 KiB | Staged LoRA adapter, 0.000205 over 16 chunks |

<details>
<summary>NemoChonk filenames, byte counts and SHA-256 checksums</summary>

| File | Bytes | SHA-256 | Use |
| - | - | - | - |
| `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` | 53,382,838,528 | `e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a` | Speed tables |
| `NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf` | 52,189,010,176 | `f4a6c4bd3ba7295386db7d239c503aa6d2787b4f3acfbf7e5b8bb3540a64869f` | 572-chunk check |
| `NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf` | 45,505,748,960 | `37dded6c3c280cd4ae6461f665302ca32cd73d32e1aff729c108a921927870e4` | 42.38 GiB, 0.030447 KLD vs Q6_K-MXFP4 |
| `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf` | 1,928,586,464 | `62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e` | Optional MTP draft |

</details>

## File choice and fidelity

Under W31 speculative verification, both code edits matched the greedy control on all five GPUs (2/2 edits, 512/512 tokens each). Only the 4090 matched the first short case. All five diverged on the second. The table counts matching token positions. KLD measures a separate distribution check on Q8_0-MXFP4.

| RTX | Short 1 | Short 2 | Edit 1 | Edit 2 | Mean KLD (8 chunks) |
| - | - | - | - | - | - |
| 5090 | 11/256 | 35/512 | 512/512 | 512/512 | 0.000000 |
| 4090 | 256/256 | 224/512 | 512/512 | 512/512 | 0.000000 |
| 3090 | 25/256 | 104/512 | 512/512 | 512/512 | 0.000001 |
| A4000 | 212/256 | 116/512 | 512/512 | 512/512 | 0.000000 |
| 3060 | 122/256 | 58/512 | 512/512 | 512/512 | 0.000000 |

On a Windows RTX 3090, Q6_K-MXFP4 completed 572/572 WikiText-2 chunks (292,864 tokens processed). Mean KLD was 0.001809 ± 0.000025 against reused stock logits. PPL was 6.6908 vs 6.6890 for stock. SameTopP was 98.045%.

An earlier Windows RTX 3090 test of **Compact H128-IQ3_S** (42.38 GiB) measured 0.030447 mean KLD against Q6_K-MXFP4 over 32 WikiText-2 chunks. Use the chonk.cpp Dual-Bank loader with `CHONK_DUALBANK_ENABLE=1`. The speed tables use a different target. Uniform-IQ3_S missed the 0.050 cutoff at 0.142915 and was excluded.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card3_quality_and_vram_envelope_dark.png">
  <img src="docs/charts_v2/card3_quality_and_vram_envelope_light.png" width="1200" alt="Peak VRAM and WikiText-2 KLD">
</picture>

### Archived Pack Evaluations (`docs/receipts/`)

We tested the same public `Q8_0-MXFP4` pack on both tasks and included `Q6_K-MXFP4` in the WikiText-2 check. We did not rerun these evaluations on `2f2ac13`.

- [LiveCodeBench v6](docs/receipts/stage3_lcb_v6_colab_g4_receipt.json) on RTX PRO 6000 with 32K context. **89.1%** (156/175 problems passed).
- [GPQA Diamond](docs/receipts/stage3_gpqa_diamond_pro6000_receipt.json) on RTX PRO 6000. **82.3%** (163/198 correct). The denominator includes 22 truncated answers at the 16K cap.
- [WikiText-2](docs/receipts/rtx3090_v2_dual_kld_receipt.json) on RTX 3090, 32 chunks with `BF16-MXFP4` as the reference. `Q8_0-MXFP4` measured **0.00211** mean KLD (98.1% same top-1) and `Q6_K-MXFP4` measured **0.00475** (96.9% same top-1).

## Qwen4-35B-A3B on a 24 GB RTX 3090

Qwen4-35B-A3B used the [Unsloth body](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with separate [V3sr companions](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/tree/main). On Windows, build `2f2ac13f27b785c79689b4f5bd628d173b51230e` kept the per-layer embedding table in host RAM. After warmup, four fresh prompts with UD-IQ4_XS and a DFlash-2 draft averaged **195.66 tok/s** during decode on the RTX 3090. A separate edit reached 247.26 tok/s. Each prompt ran once for 512 output tokens. K2048 produced 5/5 bit-exact token sequences by SHA-256 against the quantized reference. This checks repeatability on those prompts.

Use `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` from Unsloth, plus `Qwen4-35B-A3B-engram-Q8_0.gguf_file` and `dflash2-Qwen4-35B-A3B-Q4_K_M.gguf` from the companion pack. Follow the Qwen4 card's direct server instructions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card1_qwen4_exact_3090_dark.png">
  <img src="docs/charts_v2/card1_qwen4_exact_3090_light.png" width="1200" alt="Fresh Qwen4 decode and a separate edit">
</picture>

## FAQ and Troubleshooting

### Why does my Windows RTX 3090 chat run at about 75 tok/s instead of 244?

For a fresh chat, start with **First pass** (74.1 tok/s on Linux). **Immediate repeat** (243.6) reused the same Python prompt. **Code Edit 2** (244.1) was a separate edit. On repeated code, the session can predict longer stretches of tokens from earlier output.

- Match the benchmark with `--temp 0` and a greedy client. With `--temp 0.8`, sampling changes the output and can reduce draft acceptance.
- Check the PCIe link under load. At the same lane count, Gen3 has half the bandwidth of Gen4 for expert transfers. Leave VRAM free for the Windows desktop under WDDM and check the expert cache size at startup.
- Check the CUDA launcher's `--dry-run` output for `-lm none`. This disables `mmap`, which can fault weights back in from disk under memory pressure. Make sure the weights fit in host RAM.

### Why did v1.2.0 Linux CUDA crash with `SIGILL`?

The binary used GFNI instructions that some CPUs lack ([#6](https://github.com/V3sr/chonk.cpp/issues/6)). Use v1.2.2 or newer. Portable builds target AVX2, FMA, F16C and BMI2. CI runs an ISA scan for unsupported instructions. [#11](https://github.com/V3sr/chonk.cpp/pull/11) added a warning for native builds. Use `--portable` when building for another machine.

### What does the `pattern ^ses` warning mean?

The `llama.cpp` JSON Schema converter needs both anchors. Without the final `$`, the field can accept any string. Use `^ses.*$` for a single-line string starting with `ses`.

## Implementation

The [C++ and CUDA sources](csrc/) cover expert caching, graph selection, GDP3 snapshots and greedy decoding. Build [the host self-test](csrc/chonk_selftest.cpp) with a C++17 compiler. It runs without weights or a GPU.

The [consolidated patch](patches/chonk-v2.0.patch) applies to llama.cpp `80ca635e13fe0baadbb82861e5937b0400ce7ba2`.

## Reproduce the runs

Both models used build `2f2ac13f27b785c79689b4f5bd628d173b51230e`. Use the pinned llama.cpp revision and patch above. Keep the prompt order, cache state, target and draft fixed. Record total elapsed time separately from decode. [Earlier receipts](https://github.com/V3sr/chonk.cpp/tree/main/docs/receipts) document previous releases.

### Windows checks and credits

Slot #53 used `2f2ac13` on a Windows RTX 3090. For #8, three 100,000-character inputs and one 98,000-character input returned HTTP 200 from `/tokenize`. For #9, with `-c 256000` allocated, a 43-token prompt generated 1,024 tokens at 80.93 tok/s with zero logged errors. This exercised a short prompt, leaving most of the context unused. Both `nemo_vision` and `qwen_vision` returned HTTP 200 in separate image smoke tests. We did not score image accuracy.

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors under MIT. Thanks to [lesterppo for the CPU portability warning in #11](https://github.com/V3sr/chonk.cpp/pull/11) and SampleGHUsername for [#8](https://github.com/V3sr/chonk.cpp/issues/8) and [#9](https://github.com/V3sr/chonk.cpp/issues/9).

Mistral and NVIDIA pretrained NemoChonk through the Nemotron Coalition. The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) covers its weights. Attribution 2026 - Mistral. [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) uses Apache-2.0. We used [Unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and the [ggml-org projector](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).

[chonk.cpp code license](https://github.com/V3sr/chonk.cpp/blob/main/LICENSE)

### Experimental Flags

The optional `--ludicrous` mode prunes cold experts and can change generated tokens. We left it off for these runs.
