<picture><source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_hero_dark.svg"><img src="docs/visuals_v2/chonk_v2_hero_light.svg" alt="chonk.cpp v2.0 on RTX 5090: single-user decode and aggregate serving"></picture>

Run NemoChonk 95B on one 12 to 32 GB GPU by keeping frequently used experts in VRAM and the rest in system RAM.

[Quickstart](#quickstart) · [GPUs & Speed](#gpus--speed) · [Serving](#multi-user-serving--live-race) · [Quality](#quality--fidelity) · [Benchmarks](docs/BENCHMARKS.md) · [Qwen4](#qwen4-35b-a3b)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/V3sr/chonk.cpp/blob/main/release_bundle/colab_g4_nemochonk_nano.ipynb)

## Quickstart

Use 64-bit Python 3.10+, a CUDA-compatible NVIDIA driver and a CPU with AVX2, FMA, F16C and BMI2. Once [v2.0.0](https://github.com/V3sr/chonk.cpp/releases) ships, download and review your installer.

[Windows PowerShell](https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.0.0/scripts/install.ps1) · `powershell -NoProfile -File install.ps1 -Version v2.0.0 -Backend cuda`

[Linux Bash](https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.0.0/scripts/install.sh) · `bash install.sh --version v2.0.0 --backend cuda`

Save the [Q8_0 target](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) and [MTP draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) outside the install folder. Run `chonk` from the model folder. From an unpacked bundle, substitute `python chonk_launch.py --bin-dir bin` and use full model paths.

```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf -c 8192 -np 1
```

Wait for `GET /health` on port `8080` to return HTTP 200.

<details><summary>Model downloads and SHA-256 checksums</summary>

Get the Qwen4 body from Unsloth and the [four companions from V3sr](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF).

| Model | File or source | Size | Use or mean KLD |
| - | - | - | - |
| NemoChonk | [`Q8_0-MXFP4`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) | 53.38 GB | Speed tables. 0.00211 KLD vs BF16-MXFP4 |
| NemoChonk | `Q6_K-MXFP4` (uploading / staged) | 52.19 GB | 0.00475 KLD vs BF16-MXFP4. 0.001809 KLD vs stock over 572 chunks |
| NemoChonk | `DualBank-H128-IQ3_S-im256` (uploading / staged) | 42.38 GiB | 0.030447 KLD vs Q6_K-MXFP4. Set `CHONK_DUALBANK_ENABLE=1` |
| NemoChonk | [`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/blob/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) | 1.80 GiB | Optional MTP draft |
| NemoChonk | [ggml-org Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) | 1.83 GB | Vision |
| Qwen4 | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) `UD-IQ4_XS`, `UD-Q4_K_M`, `Q8_0` | Varies | Speed tests used UD-IQ4_XS shard 1. [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) lists plain `Q4_K_M`. |
| Qwen4 | [`dflash2-Qwen4-35B-A3B-Q4_K_M.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf) | 229 MiB | DFlash-2 draft for text |
| Qwen4 | [`Qwen4-35B-A3B-engram-Q8_0.gguf_file`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/Qwen4-35B-A3B-engram-Q8_0.gguf_file) | 20.27 GiB | Host embedding table. **0.0000 PLE KLD**. Keep the extension. |
| Qwen4 | [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) | 586 MiB | Vision projector |
| Qwen4 | [`adapters/qwen4_astra_wsp_v4.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/blob/main/adapters/qwen4_astra_wsp_v4.gguf) | 489 KiB | LoRA adapter. **0.000205 KLD** over 16 chunks |

| File | Bytes | SHA-256 | Use |
| - | - | - | - |
| `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` | 53,382,838,528 | `e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a` | Speed tables |
| `NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf` | 52,189,010,176 | `f4a6c4bd3ba7295386db7d239c503aa6d2787b4f3acfbf7e5b8bb3540a64869f` | 572-chunk check |
| `NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf` | 45,505,748,960 | `37dded6c3c280cd4ae6461f665302ca32cd73d32e1aff729c108a921927870e4` | 42.38 GiB, 0.030447 KLD vs Q6_K-MXFP4 |
| `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf` | 1,928,586,464 | `62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e` | Optional MTP draft |

</details>

<details><summary>Vision commands for NemoChonk and Qwen4</summary>

Run one server at a time without a draft. Add `--no-mmproj-offload` to run the image encoder on CPU.

```text
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -c 8192 -np 1
```

For Qwen4 set `CHONK_QWEN4_HOST_PLE=1` and use the patched server.

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf -c 4096 -np 1
```

Windows RTX 3090 returned HTTP 200 for both models. We tested NemoChonk with Q6_K and checked status only.

</details>

## GPUs & Speed

Recommended system RAM (planning estimates): 64 GB for Q8_0 / Q6_K · 48 GB for Compact H128-IQ3_S · 32 GB for Qwen4-35B-A3B.

| GPU | Peak VRAM (MiB) | Cold (tok/s) | Warm (tok/s) | C32 aggregate (tok/s) |
| - | - | - | - | - |
| RTX 3060 12 GB | 10,019 | 14.9 | 28.1 | N/A |
| RTX A4000 16 GB | 12,967 | 40.3 | 67.3 | N/A |
| RTX 3090 24 GB | 21,672 | 102.6 | **216.7** | **431.8** |
| RTX 4090 24 GB | 21,626 | 112.9 | **236.9** | **443.8** |
| RTX 5090 32 GB | 30,100 | 218.5 | **623.4** | **733.5** |

*Cold = first prompt on a running server; Warm = immediate repeat (decode tok/s, excluding prefill). C32 = 32 concurrent requests (aggregate output/wall, including prefill). Full per-GPU & Vast host specs in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).*

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card2_multigpu_nemochonk_dark.png"><img src="docs/charts_v2/card2_multigpu_nemochonk_light.png" width="1200" alt="Cold and Warm decode on the same Python prompt"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card5_v11_to_v20_dark.png"><img src="docs/charts_v2/card5_v11_to_v20_light.png" width="1200" alt="v1.1 and v2.0 decode and C8 throughput"></picture>

## Multi-User Serving & Live Race

Restart without the draft for 32 slots of 512 tokens each. `chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -c 16384 -np 32`

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card4_multiuser_scaling_dark.png"><img src="docs/charts_v2/card4_multiuser_scaling_light.png" width="1200" alt="Concurrent batch throughput"></picture>

<details><summary>Watch eight coding agents race on one RTX 5090 and run the examples</summary>

Linux RTX 5090 · Q8_0-MXFP4 · 8 agents · 6.9s parallel vs 16.2s serial · 2.33x faster · 261.7 tok/s · 8/8 PASS on both runs.

![Serial and parallel runs of the same eight Python tasks](docs/visuals_v2/chonk_v2_5090_8agent_race_readme.gif)

- [Generate and test eight modules](examples/chonk_swarm_demo.py)
- [Pick a solution by running tests](examples/chonk_best_of_n.py)
- [Review a Git diff in parallel](examples/chonk_pr_audit_swarm.py)

Each script accepts `--mock-server` for a CPU dry run. Run generated code in a disposable environment without secrets.

</details>

## vs Strata v0.2.36

| Dimension | Strata v0.2.36 (Ultra 47.2 GiB) | chonk.cpp v2.0 (Q8_0 49.7 GiB) |
| - | - | - |
| Format | Packaged `.strata` (rejects community GGUF) | Standard open GGUF (llama.cpp compatible) |
| Concurrent slots | `1` slot (`PARALLEL_MAX = 1`) | **`32` slots** (`733.5` / `443.8` / `431.8` tok/s) |
| Single-user decode (5090 / 4090 / 3090) | `326.5` / `139.5` / `119.7` *(published DMTP-5)* | **`218.5-623.4`** / **`112.9-236.9`** / **`102.6-216.7`** *(Cold-Warm; Diverse 4K `501.3 / 184.4 / 172.6`)* |
| Long prefill PP32K (5090) | **`10,116`** *(published)* | `3,852` |

*Published Strata Ultra numbers use different hosts, packs and prompts; neither engine timed the other's config.*

## Quality & Fidelity

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card3_quality_and_vram_envelope_dark.png"><img src="docs/charts_v2/card3_quality_and_vram_envelope_light.png" width="1200" alt="Archived task scores and WikiText-2 KLD"></picture>

Q6_K-MXFP4 measured **0.001809 mean KLD** against stock over all 572 WikiText-2 chunks.

All ten 512-token code edits matched exactly; short generations can diverge (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

## Qwen4-35B-A3B

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/charts_v2/card1_qwen4_exact_3090_dark.png"><img src="docs/charts_v2/card1_qwen4_exact_3090_light.png" width="1200" alt="Fresh Qwen4 decode and a separate edit"></picture>

On a Windows RTX 3090, four new prompts averaged **195.7 tok/s** with the embedding table in host RAM.<br>
Token SHA-256 checks gave **5/5 bit-exact** matches to the quantized reference, including a separate edit. [Qwen4 companions](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/tree/main)

## FAQ, Architecture & Receipts

<details><summary>FAQ and troubleshooting</summary>

- **Slower on Windows?** Warm repeats reuse earlier output. Match `--temp 0` on both ends. Sampling at `--temp 0.8` can reduce draft acceptance. Check PCIe under load (Gen3 vs Gen4), leave VRAM for WDDM and check `--dry-run` for `-lm none`, which disables `mmap`.
- **Linux `SIGILL`?** v1.2.0 required GFNI ([#6](https://github.com/V3sr/chonk.cpp/issues/6)). Use v1.2.2 or newer. Portable builds target AVX2, FMA, F16C and BMI2. CI checks the ISA and [#11](https://github.com/V3sr/chonk.cpp/pull/11) warns about native builds.
- **`pattern ^ses` warning?** The JSON Schema converter needs both anchors. Use `^ses.*$` for a single line starting with `ses`.

</details>

<details><summary>Architecture and expert transfers</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v2_arch_dark.svg"><img src="docs/visuals_v2/chonk_v2_arch_light.svg" alt="Expert requests share transfers from host RAM to the GPU cache"></picture>

</details>

<details><summary>Implementation, source builds and receipts</summary>

See [csrc/](csrc/) for the C++ and CUDA code that caches experts, selects graphs, saves GDP3 snapshots and runs greedy decode. You can run [the host self-test](csrc/chonk_selftest.cpp) with a C++17 compiler, no weights or GPU required.

The [consolidated patch](patches/chonk-v2.0.patch) applies to llama.cpp `80ca635e13fe0baadbb82861e5937b0400ce7ba2`.

Build `2f2ac13f27b785c79689b4f5bd628d173b51230e`. For Linux CUDA, run `bash scripts/build_linux_cuda.sh --v2.0 --portable` in the tagged checkout.

See [benchmarks and Windows checks](docs/BENCHMARKS.md) and [archived receipts](docs/receipts/).

</details>

Thanks to lesterppo for [#11](https://github.com/V3sr/chonk.cpp/pull/11) and SampleGHUsername for [#8](https://github.com/V3sr/chonk.cpp/issues/8) and [#9](https://github.com/V3sr/chonk.cpp/issues/9).

[MIT](LICENSE) · Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors. [NemoChonk weights](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) © 2026 Mistral · [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) Apache-2.0.
