# Notes for agents

- `llama_src/` is a generated tree (pinned llama.cpp plus the patches). Change code there, then export the change as a patch under `patches/`. To get a clean diff, create a worktree of `llama_src` at `HEAD`, apply `release_bundle/chonk-v1.1.patch`, `patches/chonk-v2-broadening.patch` and `patches/chonk-v2-sniper-strikes.patch`, and diff the changed files against it.
- Rebuild one target after a change with `cmake --build llama_src/build --target llama-server -j 16`. A full build takes about 12 minutes on 10 cores.
- The server hides most `llama_moe_cache` info lines at the default verbosity. Pass `-lv 5` to see them. `MOE_CACHE_STATS` (hit rate, upload MiB per token) prints at exit when `LLAMA_MOE_CACHE_STATS=1`.
- Tests: `uv run --no-project --with pytest --with pyyaml --with pillow python -m pytest tests -q`. Six tests fail on a host without the DejaVu Sans Mono font or with a restricted `PATH` (`test_v2_visual_cards.py`, two in `test_build_linux_cuda.py`). They do not depend on the launcher or the patches.
- Speed runs are sensitive to the page cache. Drop the model files from the cache before a cold run (`posix_fadvise(..., POSIX_FADV_DONTNEED)`), and do not run a build or another disk job at the same time.
- On a 12 GB card, `--moe-cache-fit` can report "no room" when the desktop holds VRAM. Pass `--moe-cache-mib` (launcher: `--cache-mib`).
