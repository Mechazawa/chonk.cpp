> HOLD / MEASURED REVIEW / DO NOT PUBLISH

# chonk.cpp v2.0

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

Strata's NemoChonk controller sets `PARALLEL_MAX = 1` in [0.2.36](https://github.com/Niko1221/Strata/blob/v0.2.36/terminal/strata_control/nemochonk_family.py#L89) and [0.2.36.1](https://github.com/Niko1221/Strata/blob/v0.2.36.1/terminal/strata_control/nemochonk_family.py#L89). The packaged engine uses `.strata` packs. The source tree includes separate GGUF code. We did not measure Strata batch throughput. Upstream llama.cpp also supports expert caching and parallel serving.

On a 5090, [Strata 0.2.36](https://github.com/Niko1221/Strata/releases/tag/v0.2.36) reports 326.5 tok/s for Ultra and 367.8 tok/s for Compact in its DMTP-5 writing benchmark. Ultra reached 10,116.3 prompt tok/s at PP32K. Our separate run measured 3,852.05. The prompts, packs and protocols differ.

Strata Compact measured 0.0669 mean KL against BF16 in [0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) and 0.0418 against the original model in the [pack card](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata). Our Compact test used Q6_K-MXFP4. Different references and samples mean these figures cannot rank the files.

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

| File | Bytes | SHA-256 | Use |
| - | - | - | - |
| `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` | 53,382,838,528 | `e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a` | Speed tables |
| `NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf` | 52,189,010,176 | `f4a6c4bd3ba7295386db7d239c503aa6d2787b4f3acfbf7e5b8bb3540a64869f` | 572-chunk check |
| `NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf` | 45,505,748,960 | `37dded6c3c280cd4ae6461f665302ca32cd73d32e1aff729c108a921927870e4` | 42.38 GiB, 0.030447 KLD vs Q6_K-MXFP4 |
| `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf` | 1,928,586,464 | `62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e` | Optional MTP draft |

Start a one-slot smoke test in the folder containing the target and draft.

```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf -c 8192 -np 1
```

Wait for `/health` on the local server to succeed. Send a short prompt. For sampled chat, restart with `--temp 0.8` and set the same temperature in the client. For a greedy control, omit `-md` and its filename and use `--temp 0`. If memory runs short, check available host RAM and VRAM, close other applications and reduce context. The launcher can print a plan with `--dry-run --vram-gib 24`. Server options such as `--moe-cache-fit` belong to `llama-server`.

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

## Qwen4-35B-A3B on a 24 GB RTX 3090

Qwen4-35B-A3B used the [Unsloth body](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with separate [V3sr companions](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/tree/main). On Windows, build `2f2ac13f27b785c79689b4f5bd628d173b51230e` kept the per-layer embedding table in host RAM. After warmup, four fresh prompts with UD-IQ4_XS and a DFlash-2 draft averaged **195.66 tok/s** during decode on the RTX 3090. A separate edit reached 247.26 tok/s. Each prompt ran once for 512 output tokens. K2048 produced 5/5 bit-exact token sequences by SHA-256 against the quantized reference. This checks repeatability on those prompts.

Use `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` from Unsloth, plus `Qwen4-35B-A3B-engram-Q8_0.gguf_file` and `dflash2-Qwen4-35B-A3B-Q4_K_M.gguf` from the companion pack. Follow the Qwen4 card's direct server instructions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card1_qwen4_exact_3090_dark.png">
  <img src="docs/charts_v2/card1_qwen4_exact_3090_light.png" width="1200" alt="Fresh Qwen4 decode and a separate edit">
</picture>

## Reproduce the runs

Both models used build `2f2ac13f27b785c79689b4f5bd628d173b51230e`. The consolidated `patches/chonk-v2.0.patch` applies to llama.cpp `80ca635e13fe0baadbb82861e5937b0400ce7ba2`. Keep the prompt order, cache state, target and draft fixed. Record total elapsed time separately from decode. [Earlier receipts](https://github.com/V3sr/chonk.cpp/tree/main/docs/receipts) document previous releases.

### Windows checks and credits

Slot #53 used `2f2ac13` on a Windows RTX 3090. For #8, three 100,000-character inputs and one 98,000-character input returned HTTP 200 from `/tokenize`. For #9, with `-c 256000` allocated, a 43-token prompt generated 1,024 tokens at 80.93 tok/s with zero logged errors. This exercised a short prompt, leaving most of the context unused. Both `nemo_vision` and `qwen_vision` returned HTTP 200 in separate image smoke tests. We did not score image accuracy.

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors under MIT. Thanks to [lesterppo for the CPU portability warning in #11](https://github.com/V3sr/chonk.cpp/pull/11) and SampleGHUsername for [#8](https://github.com/V3sr/chonk.cpp/issues/8) and [#9](https://github.com/V3sr/chonk.cpp/issues/9).

Mistral and NVIDIA pretrained NemoChonk through the Nemotron Coalition. The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) covers its weights. Attribution 2026 - Mistral. [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) uses Apache-2.0. We used [Unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and the [ggml-org projector](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).

[chonk.cpp code license](https://github.com/V3sr/chonk.cpp/blob/main/LICENSE)

### Experimental Flags

The optional `--ludicrous` mode prunes cold experts and can change generated tokens. We left it off for these runs.
