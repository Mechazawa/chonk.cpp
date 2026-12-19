# Building and running chonk.cpp on Linux

You need git, CMake 3.21+, a C++ compiler and the CUDA toolkit (12.4 or newer, 12.8 or newer for Blackwell). The NVIDIA driver must be installed to run, not to build.

## Build

```bash
./scripts/build_linux_cuda.sh
```

The script:

1. Fetches llama.cpp at the pinned base commit (`80ca635e13fe0baadbb82861e5937b0400ce7ba2`) into `llama_src/` and checks the SHA.
2. Applies `release_bundle/chonk-v1.1.patch`. Re-running is safe: an already applied patch is skipped.
3. Builds `llama-server`, `llama-cli` and `llama-perplexity` for the compute capability `nvidia-smi` reports (for example `86` on an RTX 3090).

Options:

| Flag | Effect |
| --- | --- |
| `--cuda-archs all` | Build the release arch set `75;86;89;120a-real` |
| `--cuda-archs "86;89"` | Build an explicit CMake arch list |
| `--v1.2`, `--v2` | Also apply `patches/chonk-v2-broadening.patch` and `patches/chonk-v2-sniper-strikes.patch` |
| `--no-fetch` | Build an existing `--src` tree as-is |
| `--vulkan` | Build the Vulkan backend instead of CUDA |
| `--bundle-cuda-libs` | Copy cudart, cuBLAS and NCCL next to the binaries, for hosts with only the driver |
| `--dry-run` | Print the steps without running them |

Building inside a container or on a CI runner without a driver works too. The script detects the missing `libcuda.so.1` and links with `-Wl,--allow-shlib-undefined`, the same as llama.cpp's CUDA container build.

The binaries are relocatable. Like the release builds they use an `$ORIGIN` RPATH, so you can copy or move `llama_src/build/bin` anywhere and `llama-server` still finds `libllama*.so` and `libggml*.so` next to it.

## Build in a container

`scripts/Containerfile.linux-cuda` pins the toolchain (CUDA 12.8.1 on Ubuntu 24.04 with CMake, Ninja, git and Python). The image holds no source: you mount the checkout at `/src` and the build lands in `llama_src/build/bin` on the host, same as a native build.

```bash
podman build -t localhost/chonk-linux-build:cuda12.8 -f scripts/Containerfile.linux-cuda .
podman run --rm -v "$PWD":/src:Z localhost/chonk-linux-build:cuda12.8 --cuda-archs 86
```

The container always runs with `--bundle-cuda-libs`, so the CUDA runtime from the image (about 1 GB, mostly cuBLASLt) is copied into `llama_src/build/bin` and the host needs nothing but the NVIDIA driver.

Arguments after the image name go to `build_linux_cuda.sh`, so `--v2`, `--vulkan` (needs the Vulkan SDK, not in this image) and the rest work as above. Without GPU passthrough there is no `nvidia-smi` in the container, so pass `--cuda-archs` for your card (`86` for a 3090, `89` for a 4090, `120a-real` for a 5090). Leave it out and you get the full release set `75;86;89;120a-real`, which works everywhere but takes longer to build.

Docker works the same way: replace `podman` with `docker`, drop the `:Z` and add `--user "$(id -u):$(id -g)"` so the build output isn't owned by root.

The image also has pytest, so the CPU test suite runs in it:

```bash
podman run --rm -v "$PWD":/src:Z --entrypoint python3 localhost/chonk-linux-build:cuda12.8 -m pytest -p no:cacheprovider tests/
```

## Run

Download the [Q8_0-MXFP4 target and MTP-2 draft](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF), then:

```bash
./scripts/run_chonk.sh \
  --model ~/models/nemochonk-nano/q8_trunk_mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
  --draft ~/models/nemochonk-nano/mtp_quant/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf
```

The server listens on `127.0.0.1:8080`. `run_chonk.sh` picks up `llama_src/build/bin` by default; pass `--bin-dir` for another location.

The MoE experts (46,512 MiB for Q8_0-MXFP4) are pinned in system RAM, so 64 GB of RAM is the practical minimum. Close large applications before starting; with 64 GB the server leaves about 9 GiB free.

## Less RAM than the model

With less host RAM than the experts need, build with `--disk-stream` and launch with `--disk-stream`:

```bash
./scripts/build_linux_cuda.sh --disk-stream
./scripts/run_chonk.sh --disk-stream --cache-mib 2800 --model ... --draft ...
```

The launcher then maps the model file (`-lm mmap`) and skips the RAM check. The server reads experts from disk in two ways:

- Decode and small batches read through the page cache, so the experts of the last tokens stay in RAM. Before a layer uploads its missing experts, the server calls `madvise(MADV_WILLNEED)` on them. The kernel reads them at full queue depth, and the upload does not wait on one page fault at a time.
- A batch that uses more than three quarters of the experts of a layer reads them with direct I/O. That is faster for bulk data and does not push the decode experts out of the page cache.

In this mode the server looks up experts on the host for each layer. The in-graph lookup and the router-ahead prefetch need all experts in pinned RAM, so they are off.

Measured on an RTX 3060 12 GB with 31 GiB RAM, an i9-10900KF and an NVMe that reads 3.4 GB/s, Q8_0-MXFP4 with MTP-2, 8K context:

| Case | Result |
| --- | --- |
| Decode, cold page cache, short prompt | 9.6 tok/s |
| Decode, warm page cache | 11.5 to 13.9 tok/s |
| 4,742-token prompt from a cold start, `-b 2048 -ub 2048`, 2.4 GiB MoE cache | 41 s, then 9.1 tok/s decode |
| Same, `-b 4096 -ub 4096`, 2.0 GiB MoE cache | 31 s, then 7.8 tok/s decode |
| Same host and disk without the patch (`-lm auto`, MoE cache fit of 1,313 MiB, direct I/O) | 3.9 to 5.2 tok/s decode |

Notes:

- `--moe-cache-fit` can report "no room" on a 12 GB card when the desktop holds VRAM. Pass `--cache-mib`. With the draft model, about 3,000 MiB is the limit on 12 GB.
- Decode speed follows the disk when the page cache is cold. The same host gave 5.9 tok/s cold with the disk at 870 MB/s.
- Store the model without filesystem compression. On btrfs, use a directory with `chattr +C`.
- `scripts/moe_trace_sim.py` replays a `LLAMA_MOE_CACHE_TRACE` file through a VRAM tier and a RAM tier. It shows the disk load for a given amount of RAM before you try it.

## Measured on Linux

One RTX 3090 (driver 580.196.07), 64 GB RAM, CUDA 12.8.1, Q8_0-MXFP4 with MTP-2, launcher defaults (16K context, 24GB tier). Median of three runs, 128 tokens out, prompt caching off, needle at 50% depth.

| Input tokens | Prefill tok/s | Decode tok/s | Needle |
| -: | -: | -: | --- |
| 4,355 | 1,264.90 | 101.90 | pass |
| 14,675 | 1,614.06 | 102.99 | pass |

The model is a reasoning model: with a 128 token cap the passphrase showed up in `reasoning_content`, and a separate 768 token run returned it as the final answer.
