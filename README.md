> HOLD / MEASURED REVIEW / DO NOT PUBLISH

# chonk.cpp v2.0

[Install](#install) | [Vision](#vision) | [Hardware & GPU Tiers](#choose-a-gpu) | [Race](#live-8-agent-race--workflows) | [Multi-User](#multi-user-scaling) | [Single-Request](#nemochonk-single-request-decode) | [v1.1 -> v2.0](#from-v11-to-v20) | [Model Downloads](#model-downloads-hugging-face) | [Quality & Fidelity](#file-choice-and-fidelity) | [Qwen4](#qwen4-35b-a3b-on-a-24-gb-rtx-3090) | [FAQ](#faq-and-troubleshooting) | [Implementation](#implementation) | [Reproduce](#reproduce-the-runs)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_hero_dark.svg">
  <img src="docs/visuals_v2/chonk_v2_hero_light.svg" alt="NemoChonk 95B aggregate output rates on three GPUs">
</picture>

chonk.cpp runs sparse MoE models that don't fit in VRAM. It keeps hot experts on the GPU and fetches the rest from host RAM over PCIe.

**RTX 5090, single request.** 218.53 tok/s on the first pass, 623.40 on the immediate repeat and 501.28 on diverse 4K text.

## Live 8-Agent Race & Workflows

![Eight Python tasks running serially and in parallel](docs/visuals_v2/chonk_v2_viral_race_readme.gif)

Real RTX 3090 SSE trace (Slot #55, Q6_K-MXFP4). Serial `-np 1` took 29.5s. chonk.cpp v2.0 `-np 8` took 16.4s (1.80x faster). Both passed 8/8 unit tests.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_workflows_and_economics_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/visuals_v2/chonk_v2_workflows_and_economics_light.png">
  <img src="docs/visuals_v2/chonk_v2_workflows_and_economics_light.png" width="1200" alt="Parallel coding, candidate selection and code review on one GPU">
</picture>

- [chonk_swarm_demo.py](examples/chonk_swarm_demo.py) generates and tests eight Python modules.
- [chonk_best_of_n.py](examples/chonk_best_of_n.py) tries several solutions and can run tests to pick one.
- [chonk_pr_audit_swarm.py](examples/chonk_pr_audit_swarm.py) reviews files or a Git diff in parallel.

Each script accepts `--mock-server` for a CPU dry run. Use a disposable environment for generated code.

## Multi-user scaling

When several requests need the same expert, chonk.cpp can fetch it once. We ran NemoChonk 95B with 32 concurrent requests (`-np 32`) on one card at a time.

**RTX 5090 733.5 / RTX 4090 443.8 / RTX 3090 431.8 tok/s aggregate**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card4_multiuser_scaling_dark.png">
  <img src="docs/charts_v2/card4_multiuser_scaling_light.png" width="1200" alt="Concurrent batch throughput">
</picture>

| RTX | C32 output tok/s | p95 at C8 | p95 at C16 | p95 at C32 |
| - | - | - | - | - |
| 5090 | 733.52 | 2.19 s | 3.11 s | 5.57 s |
| 4090 | 443.76 | 5.46 s | 6.07 s | 9.19 s |
| 3090 | 431.81 | 4.76 s | 6.52 s | 9.48 s |

*p95 is the time by which 95% of clients in that batch finished.*

*Method.* Linux, Q8_0-MXFP4, no draft, temperature 0. One streamed batch per setting, numbered copies of one Python task, 30 input / 128 output tokens fixed. Only the 5090 ran a 64-token warmup per request at each setting. At C32 (512 ctx/slot), we divided 4,096 output tokens by wall time including prefill. 189/189 requests finished in 18/18 batches. We didn't grade the answers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_terminal_demo_dark.svg">
  <img src="docs/visuals_v2/chonk_v2_terminal_demo_light.svg" alt="32 of 32 requests completed with the target alone, 30 in and 128 out">
</picture>

Each column doubles the number of simultaneous requests. Rates are total output tok/s.

| RTX | -np 1 | -np 2 | -np 4 | -np 8 | -np 16 | -np 32 |
| - | - | - | - | - | - | - |
| 5090 | 118.89 | 191.57 | 276.66 | 467.10 | 656.16 | 733.52 |
| 4090 | 60.94 | 87.55 | 140.78 | 186.89 | 336.33 | 443.76 |
| 3090 | 56.74 | 90.49 | 136.26 | 215.21 | 313.61 | 431.81 |

At eight requests, the 16 GB A4000 delivered 103.93 tok/s and the 12 GB 3060 delivered 33.93 tok/s. We ran those two batches separately.

### Eight Python modules on a Windows RTX 3090

We generated and tested eight modules in 22.552 s. All 8/8 passed a syntax check and two assertions each. Generation took 22.505 s for 1,718 tokens (76.34 tok/s aggregate).

Slot #53 ran eight requests at once on Q6_K-MXFP4 with no draft and temperature 0. We timed the run after startup and warmup.

The [examples/chonk_swarm_demo.py](https://github.com/V3sr/chonk.cpp/blob/v2.0.0/examples/chonk_swarm_demo.py) client executes generated Python. **It is not a sandbox.** Use a disposable environment with resource limits, no secrets and no important files. Run `--agents 8 --max-tokens 640 --timeout 180` against a server started with `-np 8 -c 16384`.

### What Strata measured

**Strata leads on PP32K across all three GPUs.** On the 5090, Ultra reported 10,116.3 prompt tok/s and we measured 3,852.05. The teams used different prompts and packs.

| Engine | Workload | RTX 5090 | RTX 4090 | RTX 3090 |
| - | - | - | - | - |
| chonk.cpp | First pass | 218.5 | 112.9 | 102.6 |
| chonk.cpp | Diverse 4K | 501.3 | 184.4 | 172.6 |
| chonk.cpp | Code Edit 1 | 380.7 | 142.2 | 127.7 |
| chonk.cpp | Code Edit 2 | 734.7 | 249.8 | 239.2 |
| chonk.cpp | Immediate repeat | 623.4 | 236.9 | 216.7 |
| chonk.cpp | Concurrent C32 (aggregate) | 733.5 | 443.8 | 431.8 |
| chonk.cpp | PP32K | 3,852 | 2,565 | 2,081 |
| Strata | Ultra DMTP-5 | 326.5 | 139.5 | 119.7 |
| Strata | Compact DMTP-5 | 367.8 | 210.3 | 146.6 |
| Strata | Controller limit (requests) | 1 | 1 | 1 |
| Strata | Ultra PP32K | 10,116 | 7,350 | 3,178 |

*Rates in tok/s.* PP32K counts prompt tokens. C32 counts total output across 32 requests. Our public `Q8_0-MXFP4` GGUF on `2f2ac13` matched the greedy control on 512/512 tokens for Code Edit 2 on each card. [Strata 0.2.36](https://github.com/Niko1221/Strata/releases/tag/v0.2.36) used a writing prompt, 128K context and Ultra or Compact `.strata` packs.

We didn't measure Strata batch throughput. The controller limit comes from source. Strata sets `PARALLEL_MAX = 1` in `nemochonk_family.py:89` in [0.2.36](https://github.com/Niko1221/Strata/blob/v0.2.36/terminal/strata_control/nemochonk_family.py#L89) and [0.2.36.1](https://github.com/Niko1221/Strata/blob/v0.2.36.1/terminal/strata_control/nemochonk_family.py#L89). Strata also ships GGUF code. Both engines publish their code under MIT. Upstream llama.cpp also supports expert caching and parallel serving.

Strata Compact measured 0.0669 mean KL against BF16 in [0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) and 0.0418 against the original model in the [pack card](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata). We used Q6_K-MXFP4 for Compact. The references and samples differ, so the KL scores cannot rank the files.

## From v1.1 to v2.0

The 5090 ran at 2.30x its v1.1 speed on first pass, 3.64x on immediate repeat and 4.11x on diverse 4K. The 3090 gained 5.3% on first pass and 59.5% on diverse 4K. The 4090 gained 64% on diverse 4K but slipped from 113.07 to 112.92 tok/s on first pass (-0.1%).

| RTX | Version | First pass | Immediate repeat | Diverse 4K | C8 | C32 |
| - | - | - | - | - | - | - |
| 5090 | [v1.1](docs/receipts/vast_rtx5090_32gb_v1_1_receipt.json) | 94.9 | 171.4 | 122.0 | 143.3 | n/a |
| 5090 | v2.0 | 218.5 | 623.4 | 501.3 | 467.1 | 733.5 |
| 4090 | [v1.1](docs/receipts/vast_rtx4090_24gb_v1_1_receipt.json) | 113.1 | 134.3 | 112.2 | 167.6 | n/a |
| 4090 | v2.0 | 112.9 | 236.9 | 184.4 | 186.9 | 443.8 |
| 3090 | [v1.1](docs/receipts/vast_rtx3090_24gb_v1_1_receipt.json) | 97.5 | 119.3 | 108.2 | 130.6 | n/a |
| 3090 | v2.0 | 102.6 | 216.7 | 172.6 | 215.2 | 431.8 |

*Linux, tok/s.* The first three rates measure decode. C8 and C32 include prefill across the batch. Both versions used 41 in / 256 out for code and 128 out per batch request. At C8, v1.1 used 45 input tokens and v2.0 used 30 input tokens. The hosts and settings changed, and v1.1 stopped at C8.

- A [separate RTX 3090 run](docs/receipts/rtx3090_arm_e_100tps_finisher_receipt.json) reached 209.1 tok/s at C8. The table uses the Linux suite common to all three cards.
- On the [same Windows RTX 3090](docs/receipts/rtx3090_v2_release_matrix_receipt.json), stock `llama.cpp` decoded at 37.2 tok/s and v1.1 (the archive's `chonk_v2_q8` entry) at 91.3 tok/s. These are three-run medians with Q8_0-MXFP4, 4K context, 3,806 input and 128 output tokens.

## Choose a GPU

Budget space in host RAM for the weights. The Q8_0-MXFP4 target and MTP draft we used for single-request CUDA tests total 51.51 GiB (55,311,424,992 bytes).

| GPU | Host RAM (GiB) | Context | Peak VRAM (MiB) | Draft | Backend |
| - | - | - | - | - | - |
| RTX 3060 12 GB | 251.73 | 8192 | 10019 | MTP | CUDA |
| RTX A4000 16 GB | 2003.89 | 16384 | 12967 | MTP | CUDA |
| RTX 3090 24 GB | 125.66 | 16384 | 21672 | MTP | CUDA |
| RTX 4090 24 GB | 503.51 | 16384 | 21626 | MTP | CUDA |
| RTX 5090 32 GB | 123.47 | 16384 | 30100 | MTP | CUDA |

*Short code, one request.* Host RAM shows installed capacity. The 16 GB RTX A4000 reported 15,352 MiB of VRAM.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_arch_dark.svg">
  <img src="docs/visuals_v2/chonk_v2_arch_light.svg" alt="Expert requests share transfers from host RAM to the GPU cache">
</picture>

## Install

You'll need AVX2, FMA, F16C and BMI2, 64-bit Python 3.10 or newer, and a compatible NVIDIA driver.

Once the [v2.0.0 release](https://github.com/V3sr/chonk.cpp/releases) has a tag and archives, download and review the installer for your OS. It checks the archive against `SHA256SUMS.txt`.

[Windows PowerShell installer](https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.0.0/scripts/install.ps1)

```powershell
powershell -NoProfile -File install.ps1 -Version v2.0.0 -Backend cuda
```

[Linux Bash installer](https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.0.0/scripts/install.sh)

```bash
bash install.sh --version v2.0.0 --backend cuda
```

For a Linux CUDA source build, run `bash scripts/build_linux_cuda.sh --v2.0 --portable` from the tagged checkout.

1. Open a new terminal and run `Get-Command chonk -All` or `type -a chonk`. Check the version and engine in `BUNDLE_INFO.txt`.
2. Save the [NemoChonk files](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/tree/main) outside the install directory. Verify them with `Get-FileHash -Algorithm SHA256 *.gguf` or `sha256sum *.gguf`.

[Model downloads and checksums](#model-downloads-hugging-face) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/V3sr/chonk.cpp/blob/main/release_bundle/colab_g4_nemochonk_nano.ipynb) [G4 setup guide](release_bundle/COLAB_G4_GUIDE.md) (RTX PRO 6000, 96 GB)

Start one slot from the folder with the target and draft.

```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf -c 8192 -np 1
```

When `/health` succeeds, send a short prompt.

- For chat, restart with `--temp 0.8` and match it in the client.
- For a greedy control, remove `-md` and its filename and set `--temp 0`.
- If memory runs short, check free RAM and VRAM, close other apps or lower the context size. Preview the launch with `--dry-run --vram-gib 24`. Pass server options like `--moe-cache-fit` to `llama-server`.

## Vision

Pick the matching [Q8_0 projector](#model-downloads-hugging-face) and run one server at a time without a draft. To save VRAM, run the image encoder on CPU with `--no-mmproj-offload`.

**NemoChonk 95B** takes the public Q8_0 target below. We used Q6_K for the image test.

```text
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -c 8192 -np 1
```

**Qwen4-35B-A3B** needs `CHONK_QWEN4_HOST_PLE=1`. Run the patched server with the first UD-IQ4_XS shard and the Q8_0 embedding file.

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf -c 4096 -np 1
```

Send an image and a question to the chat completions endpoint. On a Windows RTX 3090 (Slot #53, `2f2ac13`), `nemo_vision` and `qwen_vision` both returned HTTP 200. We checked the response status only.

## NemoChonk single request decode

We sent the same Python prompt twice to a running server. Use **First pass** for a new request and **Immediate repeat** for the same code in the same session.

Signed `2f2ac13` runs. For 3090/4090/5090 decode we kept `chonk_launch.py`'s `n_match=12` and turned startup warmup on. A4000/3060, C1 to C32, prefill and eight-chunk KLD come from the five-GPU run.

| RTX | First pass | Immediate repeat | Diverse 4K | Repeated 4K | PP4K | PP32K |
| - | - | - | - | - | - | - |
| 5090 | 218.53 | 623.40 | 501.28 | 550.06 | 2,879 | 3,852 |
| 4090 | 112.92 | 236.85 | 184.37 | 278.98 | 1,652 | 2,565 |
| 3090 | 102.64 | 216.71 | 172.57 | 254.08 | 1,128 | 2,081 |
| A4000 | 40.34 | 67.29 | 52.30 | 55.18 | 1,175 | 1,198 |
| 3060 | 14.94 | 28.11 | 19.95 | 20.34 | 374 | 384 |

*Decode, tok/s excluding prefill.* Linux, 41 in / 256 out for code, `temp=0`, `cache_prompt=false`, MTP and session n-gram speculation. Sampling (`temp > 0`) or Windows WDDM can change the rates. Each 4K column gives the median of three passes per text, 128 tokens out.

The 4090 first pass fell from 113.07 tok/s in v1.1 to 112.92 (-0.15 tok/s, -0.1%). Immediate repeats improved on all three cards.

**Code edits, decode tok/s.** Each edit matched all 512 tokens from its archived greedy control. Neither short output matched in full on any of the three cards (6/12 sequences matched overall).

| RTX | Code Edit 1 | Code Edit 2 |
| - | - | - |
| 5090 | 380.65 | 734.69 |
| 4090 | 142.19 | 249.75 |
| 3090 | 127.72 | 239.21 |

*PP counts prompt tokens/s with one output token.* PP32K used a 33,792-token context. We used the standard profile here. Two experimental 5090 prefill runs exceeded its 30,559 MiB cap.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card2_multigpu_nemochonk_dark.png">
  <img src="docs/charts_v2/card2_multigpu_nemochonk_light.png" width="1200" alt="First pass and immediate repeat of one Python prompt">
</picture>

## Model Downloads (Hugging Face)

Start with [NemoChonk Q8_0 and the MTP draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/tree/main). As of Dec 21, 2026, we counted 65.9k+ HF downloads and 305 GitHub stars. We haven't confirmed public access to the staged NemoChonk files or the staged `V3sr/Qwen4-35B-A3B-chonk-GGUF` companions.

We use `<= 0.050` mean KLD for text packs and companions, and image checks for projectors. Download upstream bodies separately. UD-IQ4_XS scored 0.160167 and is excluded from the companion pack.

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

**In the original five-GPU run, W31 matched the greedy control on 11/20 sequences** (10/10 edits, 1/10 short cases). Only the 4090 matched Short 1. Every GPU diverged on Short 2.

| RTX | Short 1 | Short 2 | Edit 1 | Edit 2 | Mean KLD (8 chunks) |
| - | - | - | - | - | - |
| 5090 | 11/256 | 35/512 | 512/512 | 512/512 | 0.000000 |
| 4090 | 256/256 | 224/512 | 512/512 | 512/512 | 0.000000 |
| 3090 | 25/256 | 104/512 | 512/512 | 512/512 | 0.000001 |
| A4000 | 212/256 | 116/512 | 512/512 | 512/512 | 0.000000 |
| 3060 | 122/256 | 58/512 | 512/512 | 512/512 | 0.000000 |

*Cells count matching token positions.* The short tests used a 49-token prompt with 256 then 512 outputs. Each GPU matched both 512-token edits. The last column gives mean KLD for Q8_0-MXFP4 on eight WikiText-2 chunks.

On a Windows RTX 3090, Q6_K-MXFP4 completed 572/572 WikiText-2 chunks (292,864 tokens processed). Mean KLD was 0.001809 ± 0.000025 against reused stock logits. PPL was 6.6908 vs 6.6890 for stock. SameTopP was 98.045%.

**Compact H128-IQ3_S** (42.38 GiB) averaged 0.030447 KLD against Q6_K-MXFP4 on 32 WikiText-2 chunks in an earlier Windows RTX 3090 run. Load it with `CHONK_DUALBANK_ENABLE=1` in chonk.cpp. The speed tests used Q8_0-MXFP4. We left out Uniform-IQ3_S because its KLD (0.142915) exceeded 0.050.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card3_quality_and_vram_envelope_dark.png">
  <img src="docs/charts_v2/card3_quality_and_vram_envelope_light.png" width="1200" alt="Peak VRAM and WikiText-2 KLD">
</picture>

### Archived Pack Evaluations (`docs/receipts/`)

These older runs used the public `Q8_0-MXFP4` pack. We did not rerun them on `2f2ac13`.

- [LiveCodeBench v6](docs/receipts/stage3_lcb_v6_colab_g4_receipt.json) on RTX PRO 6000 with 32K context. **89.1%** (156/175 problems passed).
- [GPQA Diamond](docs/receipts/stage3_gpqa_diamond_pro6000_receipt.json) on RTX PRO 6000. **82.3%** (163/198 correct). The denominator includes 22 truncated answers at the 16K cap.
- [WikiText-2](docs/receipts/rtx3090_v2_dual_kld_receipt.json) on RTX 3090, 32 chunks with `BF16-MXFP4` as the reference. `Q8_0-MXFP4` measured **0.00211** mean KLD (98.1% same top-1) and `Q6_K-MXFP4` measured **0.00475** (96.9% same top-1).

## Qwen4-35B-A3B on a 24 GB RTX 3090

Qwen4-35B-A3B averaged **195.66 tok/s** on four fresh prompts after warmup on a Windows RTX 3090. A separate edit reached 247.26 tok/s. Both rates measure decode.

We kept the per-layer embedding table in host RAM. Each prompt ran once for 512 tokens with [Unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and a DFlash-2 draft from the [V3sr companions](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/tree/main). K2048 gave 5/5 bit-exact matches against the quantized reference on these prompts, checked by token SHA-256.

Follow the Qwen4 card to start `llama-server` with these files.

- Unsloth body, `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
- Host embeddings, `Qwen4-35B-A3B-engram-Q8_0.gguf_file`
- Draft, `dflash2-Qwen4-35B-A3B-Q4_K_M.gguf`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card1_qwen4_exact_3090_dark.png">
  <img src="docs/charts_v2/card1_qwen4_exact_3090_light.png" width="1200" alt="Fresh Qwen4 decode and a separate edit">
</picture>

## FAQ and Troubleshooting

### Why is my Windows RTX 3090 chat slower than the repeat benchmark?

On Linux, the 3090 decoded the first pass at **102.6 tok/s**. It reached **216.7 tok/s** when we sent the same Python prompt again. Earlier output lets the draft predict longer spans. Code Edit 2 (239.2 tok/s) used a different request.

- Match the server and client at `--temp 0`. Sampling at `--temp 0.8` can reduce draft acceptance.
- Check PCIe under load. Gen3 gives expert transfers half the bandwidth of Gen4 at the same lane count. Check the expert cache size at startup and leave VRAM for the Windows desktop (WDDM).
- Look for `-lm none` in the CUDA launcher's `--dry-run` output. It disables `mmap` so the OS won't have to read mapped weights back from disk under memory pressure. Make sure the weights fit in RAM.

### Why did v1.2.0 Linux CUDA crash with `SIGILL`?

The binary required GFNI, which some CPUs lack ([#6](https://github.com/V3sr/chonk.cpp/issues/6)). Use v1.2.2 or newer. Portable builds target AVX2, FMA, F16C and BMI2. CI runs an ISA scan for unsupported instructions. [#11](https://github.com/V3sr/chonk.cpp/pull/11) added a warning for native builds. Use `--portable` when building for another machine.

### What does the `pattern ^ses` warning mean?

The `llama.cpp` JSON Schema converter needs both anchors. Without the final `$`, the field can accept any string. Use `^ses.*$` for a single-line string starting with `ses`.

## Implementation

See [csrc/](csrc/) for the C++ and CUDA code that caches experts, selects graphs, saves GDP3 snapshots and runs greedy decode. You can run [the host self-test](csrc/chonk_selftest.cpp) with a C++17 compiler, no weights or GPU required.

The [consolidated patch](patches/chonk-v2.0.patch) applies to llama.cpp `80ca635e13fe0baadbb82861e5937b0400ce7ba2`.

## Reproduce the runs

We ran both models on build `2f2ac13f27b785c79689b4f5bd628d173b51230e`. Use the pinned llama.cpp revision and patch above. Match the prompt order, cache state, target and draft. Time decode and the full request separately. [Earlier receipts](https://github.com/V3sr/chonk.cpp/tree/main/docs/receipts) document previous releases.

### Windows checks and credits

On a Windows RTX 3090 (Slot #53, `2f2ac13`), we checked both Windows fixes.

- #8. `/tokenize` returned HTTP 200 for three 100,000-character inputs and one 98,000-character input.
- #9. With `-c 256000` allocated, a 43-token prompt generated 1,024 tokens at 80.93 tok/s with zero logged errors. Most of the context stayed empty.

chonk.cpp builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors (MIT). Thanks to [lesterppo for the CPU portability warning in #11](https://github.com/V3sr/chonk.cpp/pull/11) and SampleGHUsername for [#8](https://github.com/V3sr/chonk.cpp/issues/8) and [#9](https://github.com/V3sr/chonk.cpp/issues/9).

Mistral and NVIDIA pretrained NemoChonk through the Nemotron Coalition. The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) covers its weights. Attribution 2026 - Mistral. [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) uses Apache-2.0. We used [Unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and the [ggml-org projector](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).

[chonk.cpp code license](https://github.com/V3sr/chonk.cpp/blob/main/LICENSE)

### Experimental Flags

We left `--ludicrous` off. It prunes cold experts and can change the output.
