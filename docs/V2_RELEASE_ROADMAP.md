# chonk.cpp Prebuilt Release Architecture

chonk.cpp ships prebuilt binaries and 1-line installers alongside the cross-platform GPU tier launcher so users do not need to clone `llama.cpp`, apply patches, or compile CUDA manually.

## Release Artifacts

Each manual `workflow_dispatch` release build produces four self-contained archives from pinned `llama.cpp` commit `80ca635e13fe0baadbb82861e5937b0400ce7ba2`, verified against `SHA256SUMS.txt` and bound to the exact built commit SHA:

- `linux-x64-cuda`: Ubuntu binaries (`llama-server`, `llama-cli`, `llama-perplexity`) for `sm_75;sm_86;sm_89;sm_120a-real`, bundled CUDA 12.8 shared runtime libs, `chonk_launch.py`, and `scripts/run_chonk.sh`.
- `windows-x64-cuda`: Windows binaries (`llama-server.exe`, `llama-cli.exe`, `llama-perplexity.exe`), CUDA 12.8 runtime DLLs, `chonk_launch.py`, and `release_bundle/run_nemochonk_3090_108tps.ps1`.
- `linux-x64-vulkan`: Linux Vulkan binaries (`-DGGML_VULKAN=ON`) for AMD/Intel 12GB+ GPUs with `LLAMA_NEMOCHONK_GDP3=0`.
- `windows-x64-vulkan`: Windows Vulkan binaries (`-DGGML_VULKAN=ON`) for AMD/Intel 12GB+ GPUs with `LLAMA_NEMOCHONK_GDP3=0`.

## Patch Stack Toggle

- Default `v1.2+` builds (`apply_v2_broadening=true`) apply all three patches cleanly in order: `release_bundle/chonk-v1.1.patch`, `patches/chonk-v2-broadening.patch`, and `patches/chonk-v2-sniper-strikes.patch`.
- Setting `apply_v2_broadening=false` builds a `v1.1` hotfix bundle using only `release_bundle/chonk-v1.1.patch`.

## 1-Line Public Installers

- Linux: `curl -fsSL https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.sh | bash`
- Windows: `irm https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.ps1 | iex`

Both installers verify `SHA256SUMS.txt` fail-closed before extraction, stage upgrades atomically with backup/rollback, auto-detect NVIDIA CUDA vs Vulkan, install the `chonk` CLI shim, and print the 1-line `chonk --model ...` command.
