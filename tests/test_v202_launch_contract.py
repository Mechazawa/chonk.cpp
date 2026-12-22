"""CPU-only launcher and release workflow contracts. No server or GPU needed."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chonk_launch as cl


MODEL = Path("NemoChonk.gguf")
DRAFT = Path("mtp.gguf")
SPEC_KEYS = (
    "LLAMA_ARG_MODEL_DRAFT",
    "LLAMA_ARG_SPEC_DRAFT_MODEL",
    "LLAMA_ARG_SPEC_DRAFT_HF_REPO",
    "LLAMA_ARG_SPEC_TYPE",
    "LLAMA_ARG_SPEC_SYNTH_LEN",
    "LLAMA_ARG_SPEC_SYNTH_RATES",
)
SHARE = "LLAMA_ARG_MOE_CACHE_CPU_SHARE"
TAIL = "CHONK_COLD_TAIL_THRESH"


def plan(**kwargs):
    return cl.create_launch_plan(bin_dir=Path("bin"), model=MODEL, dry_run=True, threads=2, **kwargs)


@pytest.fixture
def launches(monkeypatch):
    calls = []
    for key in (*SPEC_KEYS, SHARE, TAIL, "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        monkeypatch.delenv(key, raising=False)

    def capture(cmd, **kwargs):
        calls.append((cmd, kwargs.get("env")))
        return subprocess.CompletedProcess(cmd, 0, stdout="Test GPU, 8.9, 24576\n", stderr="")

    monkeypatch.setattr(subprocess, "run", capture)
    return calls


def test_projector_cli(launches, capsys):
    args = ["-m", str(MODEL), "--skip-ram-check", "--mmproj-on-demand"]
    with pytest.raises(SystemExit) as exc:
        cl.main(args)
    assert exc.value.code == 2
    assert "--mmproj-on-demand requires --mmproj" in capsys.readouterr().err
    assert not launches
    assert cl.main([*args, "--mmproj", "vision.gguf"]) == 0
    cmd, _ = launches[-1]
    assert cmd[cmd.index("--mmproj") + 1] == "vision.gguf"
    assert cmd.count("--mmproj-on-demand") == 1
    with pytest.raises(cl.LaunchConfigError, match="requires --mmproj"):
        plan(mmproj_on_demand=True)


@pytest.mark.parametrize("tier", ["12GB", "16GB", "24GB", "32GB", "48GB", "96GB"])
def test_projector_warning(tier):
    projector = Path("vision.gguf")
    p = plan(vram_tier=tier, mmproj=projector)
    assert "--mmproj-on-demand" not in p.cmd
    warnings = cl.collect_launch_warnings(p, model=MODEL, mmproj=projector)
    assert any("--mmproj-on-demand" in w and "between images" in w for w in warnings) == (tier != "96GB")


@pytest.mark.parametrize("draft", [False, True])
def test_parent_overrides_removed(launches, monkeypatch, capsys, draft):
    ambient = {
        "GGML_CUDA_DISABLE_GRAPHS": "0", "LLAMA_MOE_CACHE_IN_GRAPH": "0",
        "LLAMA_MOE_CACHE_TRACE": "1", "LLAMA_GRAPH_REUSE_DISABLE": "1",
        "GGML_CUDA_NO_PINNED": "1", TAIL: "0.08", SHARE: "0.5",
        "LLAMA_ARG_MODEL_DRAFT": "private.gguf", "LLAMA_ARG_SPEC_DRAFT_MODEL": "private.gguf",
        "LLAMA_ARG_SPEC_TYPE": "draft-mtp",
    }
    for key, value in ambient.items():
        monkeypatch.setenv(key, value)
    args = ["-m", str(MODEL), "--skip-ram-check"]
    if draft:
        args.extend(["--draft", str(DRAFT)])
    assert cl.main(args) == 0
    cmd, env = launches[-1]
    assert ("--spec-type" in cmd) == draft
    assert not ambient.keys() & env.keys()
    assert all(os.environ[k] == v for k, v in ambient.items())
    warning = capsys.readouterr().err
    assert "warning:" in warning and "private.gguf" not in warning
    assert all(k in warning for k in ambient)


def test_cli_draft_alone_removes_share(launches, monkeypatch):
    monkeypatch.setenv(SHARE, "0.5")
    assert cl.main(["-m", str(MODEL), "--draft", str(DRAFT), "--skip-ram-check"]) == 0
    assert SHARE not in launches[-1][1]


@pytest.mark.parametrize("key", SPEC_KEYS)
def test_env_only_draft_rejected(key):
    p = plan()
    with pytest.raises(cl.LaunchConfigError, match=key):
        cl.validate_launch_plan(replace(p, env={**p.env, key: "draft-mtp"}))


@pytest.mark.parametrize("value", ["0.5", "-1", "nan", "inf", "bad"])
def test_spec_share_guard(value):
    p = plan(draft=DRAFT)
    with pytest.raises(cl.LaunchConfigError, match=SHARE):
        cl.validate_launch_plan(replace(p, env={**p.env, SHARE: value}))


def test_ludicrous_preserves_tail_and_disables_prefetch(launches, monkeypatch):
    monkeypatch.setenv(TAIL, "0.04")
    monkeypatch.setenv(SHARE, "0.1")
    assert cl.main(["-m", str(MODEL), "--skip-ram-check", "--ludicrous", "--experimental-prefetch"]) == 0
    cmd, env = launches[-1]
    assert "--ludicrous" in cmd
    assert env[TAIL] == "0.04" and env[SHARE] == "0.1"
    assert env["LLAMA_CHONK_MOE_PREFETCH"] == env["LLAMA_NEMOCHONK_MOE_PREFETCH"] == "0"


@pytest.mark.parametrize("mask,index,expected", [
    (None, None, "0"), ("2", None, "2"), ("3,1", None, "3,1"),
    ("GPU-01234567-89ab-cdef-0123-456789abcdef", None, "GPU-01234567-89ab-cdef-0123-456789abcdef"),
    ("2", "1", "1"),
])
def test_selected_device(launches, monkeypatch, mask, index, expected):
    if mask is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    args = ["-m", str(MODEL), "--skip-ram-check"]
    if index is not None:
        args.extend(["--gpu-index", index])
    assert cl.main(args) == 0
    (probe, _), (_, env) = launches
    first = expected.split(",")[0]
    assert f"--id={first}" in probe
    assert env["CUDA_VISIBLE_DEVICES"] == expected
    if first.isdigit():
        assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["LLAMA_MOE_CACHE_FILL_CTAS"] == "8"


@pytest.mark.parametrize("mask", ["", "-1"])
def test_empty_device_mask_never_probes_zero(launches, monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    assert cl.main(["-m", str(MODEL), "--skip-ram-check"]) == 2
    assert not launches


@pytest.mark.parametrize("cap,gib,ctas", [
    ("7.5", 16, 4), ("8.0", 32, 4), ("8.6", 24, 4), ("8.9", 24, 8), ("12.0", 32, 8),
    ("unknown", 12, 4), ("unknown", 24, 4), ("unknown", 32, 8), ("unknown", 96, 8),
])
def test_nemo_fill_ctas(cap, gib, ctas):
    p = plan(smi_runner=lambda _: f"Test GPU, {cap}, {gib * 1024}")
    assert p.env["LLAMA_MOE_CACHE_FILL_CTAS"] == str(ctas)


@pytest.mark.parametrize("tier,force,last", [
    ("16GB", False, 31), ("24GB", False, 30), ("96GB", False, 31), ("96GB", True, 30),
])
def test_wide_verify_buckets(tier, force, last):
    p = plan(vram_tier=tier, force_cmoe=force, n_parallel=1, draft=DRAFT)
    assert p.env["LLAMA_SPEC_VERIFY_BUCKETS"] == f"1,2,4,8,16,24,{last}"


@pytest.mark.parametrize("slots,depth,expected", [
    (1, 0, 0), (1, 1, 1), (1, 3, 3), (1, 5, 5), (2, 4, 2), (8, 1, 1), (10, 4, 2), (11, 4, 1), (15, 4, 1), (16, 2, 1),
])
def test_effective_depth(slots, depth, expected):
    p = plan(n_parallel=slots, draft=DRAFT, spec_depth=depth)
    assert p.cmd[p.cmd.index("--spec-draft-n-max") + 1] == str(expected)
    if slots == 1:
        assert p.env["LLAMA_SPEC_MTP_BUCKETS"] == ",".join(map(str, range(1, expected + 1)))
    else:
        assert "LLAMA_SPEC_MTP_BUCKETS" not in p.env


def test_resident_default_depth():
    p = plan(vram_tier="96GB", draft=DRAFT)
    assert p.profile.default_n_parallel == 8
    assert p.profile.default_spec_depth == 2
    assert p.cmd[p.cmd.index("--spec-draft-n-max") + 1] == "2"


@pytest.mark.parametrize("slots", [17, 32])
def test_zero_draft_capacity(slots):
    with pytest.raises(cl.LaunchConfigError, match="--draft.*16"):
        plan(n_parallel=slots, draft=DRAFT)
    assert "--spec-type" not in plan(n_parallel=slots).cmd


@pytest.mark.parametrize("args", [
    ["--cache-mib", "-1"], ["--cache-mib", "1024", "--vram-tier", "96GB"],
    ["--cache-mib", "1024", "--backend", "vulkan"],
])
def test_invalid_fixed_cache(launches, capsys, args):
    assert cl.main(["-m", str(MODEL), "--skip-ram-check", *args]) == 2
    assert "--cache-mib" in capsys.readouterr().err
    assert all(cmd[0] == "nvidia-smi" for cmd, _ in launches)


def test_forced_fixed_cache():
    cmd = plan(vram_tier="96GB", force_cmoe=True, cache_mib=1024).cmd
    assert "-cmoe" in cmd and "--moe-cache-fit" not in cmd
    assert cmd[cmd.index("--moe-cache-mib") + 1] == "1024"


def build_steps():
    workflow = ROOT / ".github/workflows/release-binaries.yml"
    return yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["build"]["steps"]


def test_windows_cuda_assignment_precedes_cmd_block():
    steps = build_steps()
    win = next(s["run"] for s in steps if s.get("shell") == "cmd" and "%EXTRA_CUDA_V2%" in s["run"])
    linux = next(s["run"] for s in steps if s.get("name") == "Configure and build (Linux)")
    flag = "-DCHONK_SM120A_MXFP4_TC=ON"
    assert f"--cmake-arg {flag}" in linux
    before, cuda = win.split('if "${{ matrix.backend }}"=="cuda" (')
    assert before.index('set "EXTRA_CUDA_V2="') < before.index('if "${{ needs.resolve-config.outputs.use_v2_0 }}"=="true" (')
    assert f'set "EXTRA_CUDA_V2={flag}"' in before
    assert before.rstrip().endswith(")")
    assert 'set "EXTRA_CUDA_V2=' not in cuda
    assert "%EXTRA_CUDA_V2%" in cuda.split(") else (")[0]


def test_both_cuda_jobs_verify_cache_before_packaging(tmp_path):
    steps = build_steps()
    index = next(i for i, s in enumerate(steps) if "CHONK_SM120A_MXFP4_TC:BOOL=ON" in s.get("run", ""))
    check = steps[index]
    assert check["if"] == "matrix.backend == 'cuda' && needs.resolve-config.outputs.use_v2_0 == 'true'"
    assert check["shell"] == "python"
    names = [s.get("name") for s in steps]
    for platform in ("Linux", "Windows"):
        assert names.index(f"Configure and build ({platform})") < index < names.index(f"Stage and package bundle ({platform})")
    cache = tmp_path / "build/CMakeCache.txt"
    cache.parent.mkdir()
    for value, ok in [(None, False), ("OFF", False), ("ONLY", False), ("ON", True)]:
        if value is not None:
            cache.write_bytes(f"CHONK_SM120A_MXFP4_TC:BOOL={value}\r\n".encode())
        result = subprocess.run([sys.executable, "-c", check["run"]], cwd=tmp_path, capture_output=True)
        assert (result.returncode == 0) == ok
