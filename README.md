> HOLD / MEASURED REVIEW / DO NOT PUBLISH

# chonk.cpp v2.0

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_hero_dark.svg">
  <img src="docs/visuals_v2/chonk_v2_hero_light.svg" alt="chonk.cpp hero">
</picture>

NemoChonk 95B at `-np 32`, one GPU per run

**RTX 5090 733.5 / RTX 4090 443.8 / RTX 3090 431.8 generated tok/s over wall time.**

At C32, each request generated 128 tokens. Rates divide 4,096 generated tokens by elapsed time, including prefill. Across the three GPUs, 18/18 matched waves completed with zero request errors.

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
  <img src="docs/visuals_v2/chonk_v2_terminal_demo_light.svg" alt="chonk.cpp terminal demo">
</picture>

## Same workload on all three GPUs

With `-np 8`, `-np 16` and `-np 32`, chonk.cpp groups work for the same experts across simultaneous requests. Each column below is a separate batch. The rates measure total output across all requests.

Generated tokens per second over wall time. Each batch used 128 outputs per request.

| RTX | -np 1 | -np 2 | -np 4 | -np 8 | -np 16 | -np 32 |
| - | - | - | - | - | - | - |
| 5090 | 118.89 | 191.57 | 276.66 | 467.10 | 656.16 | 733.52 |
| 4090 | 60.94 | 87.55 | 140.78 | 186.89 | 336.33 | 443.76 |
| 3090 | 56.74 | 90.49 | 136.26 | 215.21 | 313.61 | 431.81 |

At eight requests, the 16 GB A4000 delivered 103.93 tok/s and the 12 GB 3060 delivered 33.93 tok/s. These two batches are outside the 18-wave comparison.

### Strata 0.2.36 comparison

The [NemoChonk controller](https://github.com/Niko1221/Strata/blob/v0.2.36/terminal/strata_control/nemochonk_family.py#L89) sets `PARALLEL_MAX = 1`. Our single process completed 8, 16 and 32 concurrent requests. We measured no Strata batch rate. chonk.cpp uses open GGUF files. Strata uses its own proprietary `.strata` pack.

The [Strata release table](https://github.com/Niko1221/Strata/releases/tag/v0.2.36) reports 326.5 tok/s on a 5090 and 119.7 on a 3090 for single-user Ultra DMTP-5 on its writing prompt. Strata reports the higher 5090 PP32K rate, 10,116 vs 3,852 prompt tok/s. The prompts, packs and protocols differ.

Compact measured 0.0304 KLD over 32 WikiText-2 chunks against Q8. [Strata Compact](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) reports 0.0669 on 36 prompts against BF16. Those different references and inputs prevent a direct quality ranking.

Check that the context allocation leaves room for output tokens.

## Choose a GPU

NemoChonk keeps most experts in host memory. The GPU caches the experts it uses most and fetches others over PCIe. These CUDA machines ran the same Q8_0-MXFP4 target and MTP draft. Together the files occupy 55,311,424,992 bytes, about 52 GiB. Host RAM is installed capacity. Peak VRAM covers the short code test.

| GPU | Host RAM (GiB) | Context | Peak VRAM (MiB) | Draft | Backend |
| - | - | - | - | - | - |
| RTX 3060 12 GB | 251.73 | 8192 | 10019 | MTP | CUDA |
| RTX A4000 16 GB | 2003.89 | 16384 | 12967 | MTP | CUDA |
| RTX 3090 24 GB | 125.45 | 16384 | 21690 | MTP | CUDA |
| RTX 4090 24 GB | 503.52 | 16384 | 21696 | MTP | CUDA |
| RTX 5090 32 GB | 251.41 | 16384 | 30174 | MTP | CUDA |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_arch_dark.svg">
  <img src="docs/visuals_v2/chonk_v2_arch_light.svg" alt="chonk.cpp arch">
</picture>

## Install

Use an AVX2 system with 64-bit Python 3.10 or newer and a compatible NVIDIA driver. Check that the [release](https://github.com/V3sr/chonk.cpp/releases) is v2.0.0. Download and review the installer for your OS from that tag. The installer checks the archive against `SHA256SUMS.txt`.

[Windows PowerShell installer](https://github.com/V3sr/chonk.cpp/blob/v2.0.0/scripts/install.ps1)

```powershell
powershell -File install.ps1
```

[Linux Bash installer](https://github.com/V3sr/chonk.cpp/blob/v2.0.0/scripts/install.sh)

```bash
bash install.sh
```

Open a new terminal. Run `chonk -h` and check that the launcher lists `-m`, `-md` and `-np`. Download the [two NemoChonk files](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/tree/main) separately. Start in the folder containing both files.

```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf -c 8192 -np 1
```

Send one short prompt first. Check the response and available VRAM before increasing the slot count. For image inputs, use the matching projector in the model card.

## NemoChonk single request decode

Single-request decode excludes prefill. Short code used 41 tokens in and 256 out. The two 4K columns show median decode across three runs with 128 outputs. PP measures prompt processing with one output. All rates are in tok/s.

| RTX | Cold | Warm | Diverse 4K | Repeated 4K | PP4K | PP32K |
| - | - | - | - | - | - | - |
| 5090 | 182.95 | 541.68 | 409.83 | 517.93 | 2,879 | 3,852 |
| 4090 | 83.50 | 244.59 | 165.85 | 291.45 | 1,652 | 2,565 |
| 3090 | 74.07 | 243.57 | 161.73 | 268.26 | 1,128 | 2,081 |
| A4000 | 40.34 | 67.29 | 52.30 | 55.18 | 1,175 | 1,198 |
| 3060 | 14.94 | 28.11 | 19.95 | 20.34 | 374 | 384 |

Two experimental RTX 5090 prefill runs exceeded the VRAM limit. This table uses the standard configuration.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card2_multigpu_nemochonk_dark.png">
  <img src="docs/charts_v2/card2_multigpu_nemochonk_light.png" width="1200" alt="Warm code across GPUs">
</picture>

## File choice and fidelity

Under W31 speculative verification, both code edits matched the greedy control on all five GPUs (2/2 edits, 512/512 tokens each). Only the 4090 matched short_cold. All five diverged on short_warm. The table counts matching token positions. KLD measures a separate distribution check on Q8_0-MXFP4.

| RTX | Short cold | Short warm | Edit 1 | Edit 2 | Mean KLD (8 chunks) |
| - | - | - | - | - | - |
| 5090 | 11/256 | 35/512 | 512/512 | 512/512 | 0.000000 |
| 4090 | 256/256 | 224/512 | 512/512 | 512/512 | 0.000000 |
| 3090 | 25/256 | 104/512 | 512/512 | 512/512 | 0.000001 |
| A4000 | 212/256 | 116/512 | 512/512 | 512/512 | 0.000000 |
| 3060 | 122/256 | 58/512 | 512/512 | 512/512 | 0.000000 |

On a Windows RTX 3090, Q6_K-MXFP4 completed 572/572 WikiText-2 chunks (292,864 tokens). Mean KLD was 0.001809 ± 0.000025 against reused stock logits. PPL was 6.6908 vs 6.6890 for stock. SameTopP was 98.045%.

**Drop #2 Compact**

In a separate 32-chunk WikiText-2 test, `H128-IQ3_S` (42.38 GiB) passed the 0.050 KLD limit at 0.0304. The Uniform-IQ3_S ablation measured 0.1429 and is excluded from the release.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card3_quality_and_vram_envelope_dark.png">
  <img src="docs/charts_v2/card3_quality_and_vram_envelope_light.png" width="1200" alt="Peak VRAM and WikiText-2 KLD">
</picture>

## Qwen4-35B-A3B on a 24 GB RTX 3090

[Drop #1 Qwen4-35B-A3B](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/tree/main) offers multiple tiers. On Windows, build `2f2ac13f27b785c79689b4f5bd628d173b51230e` kept the per-layer embedding table in host RAM. With UD-IQ4_XS and a DFlash-2 draft, four fresh prompts averaged **195.66 tok/s** during decode on the RTX 3090. A separate edit reached 247.26 tok/s. Each prompt ran once for 512 output tokens. K2048 produced 5/5 bit-exact token sequences by SHA-256 against the quantized reference. This checks repeatability on those prompts.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card1_qwen4_exact_3090_dark.png">
  <img src="docs/charts_v2/card1_qwen4_exact_3090_light.png" width="1200" alt="Fresh Qwen4 decode and a separate edit">
</picture>

## Reproduce the runs

Both models used build `2f2ac13f27b785c79689b4f5bd628d173b51230e` (consolidated `patches/chonk-v2.0.patch` on pinned `llama.cpp` base `80ca635e13fe0baadbb82861e5937b0400ce7ba2`). Keep the prompt order, cache state, target and draft fixed. Record total elapsed time separately from decode. [Earlier receipts](https://github.com/V3sr/chonk.cpp/tree/main/docs/receipts) document previous releases.

Thanks to the reporters of [#8](https://github.com/V3sr/chonk.cpp/issues/8) and [#9](https://github.com/V3sr/chonk.cpp/issues/9). Both fixes and multimodal `--mmproj` vision (NemoChonk-95B and Qwen4-35B-A3B) passed live Windows RTX 3090 verification on build `2f2ac13` (0 crashes across 100K-character `/tokenize` stress runs, 1,024 tokens at 80.93 tok/s at `-c 256000` with 0 CUDA errors).

The [MIT license](https://github.com/V3sr/chonk.cpp/blob/main/LICENSE) covers the code. See the [NemoChonk](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) and [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) licenses for the weights.

### Experimental Flags

The `ludicrous` option is off by default. Prefix its name with two hyphens to opt in. Cold expert pruning can change generated tokens. The headline runs leave it off.
