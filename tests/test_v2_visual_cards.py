"""Fast unit & integration tests for scripts/generate_v2_cards.py."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageColor

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
RECEIPTS_DIR = REPO_ROOT / "docs" / "receipts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_v2_cards as gvc  # noqa: E402


def _copy_required_receipts(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for pattern in (
        "vast_*_receipt.json",
        "rtx3090_v2_dual_kld_receipt.json",
        "rtx3090_wikitext2_kld_receipt.json",
        "rtx3090_arm_e_100tps_finisher_receipt.json",
    ):
        for src in RECEIPTS_DIR.glob(pattern):
            shutil.copy2(src, dst / src.name)


def test_fail_closed_rejects_tampered_vast_receipt(tmp_path: Path) -> None:
    """Any mutation to a signed vast_*_receipt.json must abort fail-closed."""
    rdir = tmp_path / "receipts"
    _copy_required_receipts(rdir)

    target = rdir / "vast_rtx5090_32gb_v1_1_receipt.json"
    data = json.loads(target.read_text(encoding="utf-8"))
    # Tamper a single benchmark number without updating signature_sha256
    data["suites"]["short_code"]["warm_tps"] = 999.9
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")

    with pytest.raises(gvc.ReceiptVerificationError, match="SHA-256 signature mismatch"):
        gvc.load_verified_bundle(rdir, require_live=True)


def test_fail_closed_rejects_resigned_synthetic_receipt(tmp_path: Path) -> None:
    """Even a canonically re-signed synthetic/simulated receipt must be rejected."""
    rdir = tmp_path / "receipts"
    _copy_required_receipts(rdir)

    target = rdir / "vast_rtx4090_24gb_v1_1_receipt.json"
    data = json.loads(target.read_text(encoding="utf-8"))
    data["mode"] = "synthetic"
    data["signature_sha256"] = gvc.compute_canonical_signature(data)
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")

    with pytest.raises(gvc.ReceiptVerificationError, match="Non-live receipt rejected"):
        gvc.load_verified_bundle(rdir, require_live=True)


def test_fail_closed_rejects_unsigned_receipt(tmp_path: Path) -> None:
    rdir = tmp_path / "receipts"
    _copy_required_receipts(rdir)

    target = rdir / "vast_rtx3060_12gb_v1_1_receipt.json"
    data = json.loads(target.read_text(encoding="utf-8"))
    data.pop("signature_sha256", None)
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")

    with pytest.raises(gvc.ReceiptVerificationError, match="Missing or invalid signature_sha256"):
        gvc.load_verified_bundle(rdir, require_live=True)


def test_exact_measured_wall_and_warm_metrics() -> None:
    """Verify exact measured warm 1-user and 8-user wall-clock throughput across all live Vast.ai GPUs."""
    bundle = gvc.load_verified_bundle(RECEIPTS_DIR, require_live=True)
    by_name = {g.short_name: g for g in bundle.multigpu}

    expected_wall_8x = {
        "RTX 3060": 23.54,
        "RTX A4000": 75.47,
        "RTX 3090": 130.63,
        "RTX 4090": 167.58,
        "RTX 5090": 143.32,
        "RTX A6000": 145.11,
    }
    for gpu_name, expected in expected_wall_8x.items():
        assert gpu_name in by_name, f"Missing live receipt for {gpu_name}"
        entry = by_name[gpu_name]
        assert entry.wall_8u_tps == pytest.approx(expected, abs=0.05)
        suites = gvc.verify_receipt_file(RECEIPTS_DIR / entry.filename)["suites"]
        raw_warm = suites["short_code"]["timings"][-1]["predicted_per_second"]
        assert entry.warm_1u_tps == round(raw_warm, 2)
        slot8 = suites["multiuser_1_2_4_8"]["slots"]["8"]
        wall_rate = slot8["total_tokens"] / slot8["elapsed_s"]
        assert entry.wall_8u_tps == pytest.approx(wall_rate, abs=0.05)

    assert by_name["RTX 5090"].warm_1u_tps == pytest.approx(171.36, abs=0.05)
    assert by_name["RTX 3090"].warm_1u_tps == pytest.approx(119.28, abs=0.05)

    # Confirm live Stage 3 discovery picks up verified LCB v6 + GPQA while keeping TB4.1 & DeepSWE pending
    panels = {p.key: p for p in bundle.mainstream}
    assert panels["lcb_v6"].status == "verified"
    assert panels["lcb_v6"].score_pct == pytest.approx(89.14, abs=0.02)
    assert panels["gpqa"].status == "verified"
    assert panels["gpqa"].score_pct == pytest.approx(82.32, abs=0.02)
    assert panels["terminal_bench"].status == "pending"
    assert panels["deep_swe"].status == "pending"
    assert bundle.qwen4.p1_parity_verified is True


def test_qwen4_and_kld_verified_numbers() -> None:
    """Confirm Qwen4-35B-A3B and WikiText-2 KLD metrics match signed live receipts."""
    bundle = gvc.load_verified_bundle(RECEIPTS_DIR, require_live=True)

    q = bundle.qwen4
    assert q.p0_warm_tps == pytest.approx(131.92, abs=0.05)
    assert q.speedup_p0_vs_cpu_mtp == pytest.approx(4.39, abs=0.02)
    assert q.bit_exact_passed == 6
    assert q.bit_exact_total == 6

    k = bundle.kld
    assert k.q8_mean_kld == pytest.approx(0.002111, abs=1e-6)
    assert k.q6_mean_kld == pytest.approx(0.004750, abs=1e-6)
    assert k.kld_gate == pytest.approx(0.0100, abs=1e-6)


def _check_gpu_bar_lengths(img: Image.Image, bundle: gvc.VerifiedBundle) -> None:
    """Read the actual horizontal bar pixels so correct text cannot conceal a distorted axis."""
    bar_l = 452
    pixels = img.load()
    entries = sorted(bundle.multigpu, key=lambda e: (e.vram_gb, e.diverse_4k_tps, e.short_name))
    row_step = 70.0 if bundle.pro6000_warm_1u_tps is not None else 80.0
    measured_widths: list[int] = []
    expected_rates: list[float] = []
    for idx, entry in enumerate(entries):
        cy = 384.0 + 32.0 + idx * row_step
        for y_off, rate in ((-14, entry.diverse_4k_tps), (14, entry.warm_1u_tps)):
            y = int(round(cy + y_off))
            x = bar_l
            while x < img.width and pixels[x, y][1] > 110:
                x += 1
            measured_widths.append(x - bar_l)
            expected_rates.append(rate)
    scale = max(measured_widths) / max(expected_rates)
    assert measured_widths == pytest.approx([rate * scale for rate in expected_rates], abs=2.5)


def test_generate_all_cards_zero_overlaps_zero_clips_and_honest_pending(tmp_path: Path) -> None:
    """Render all 3 cards and verify dimensions, 0 overlaps, 0 clips, and honest pending panels."""
    out_dir = tmp_path / "visuals_v2"
    # Keep this pending-state test valid when real Stage 3 files arrive.
    rdir = tmp_path / "receipts"
    _copy_required_receipts(rdir)
    result = gvc.generate_all_v2_cards(rdir, out_dir, require_live=True)

    descriptions = {}
    for card_key in ("card1", "card2", "card3", "card4"):
        audit = result["audits"][card_key]
        assert audit["overlaps"] == 0, f"{card_key} had overlaps"
        assert audit["clips"] == 0, f"{card_key} had clipped boxes"
        assert audit["text_elements"] >= 16
        assert audit["min_font_px"] >= 30
        assert audit["crop_margin_px"] >= 60

        png_path = Path(result["outputs"][card_key])
        assert png_path.is_file()
        with Image.open(png_path) as img:
            assert img.size == (gvc.OUT_W, gvc.OUT_H)
            assert img.size == (1920, 1080)
            assert img.format == "PNG"
            paper = Image.new("RGB", img.size, img.getpixel((0, 0)))
            bounds = ImageChops.difference(img, paper).getbbox()
            assert bounds and bounds[1] >= 60 and bounds[3] <= 1020
            if card_key == "card1":
                _check_gpu_bar_lengths(img, result["bundle"])
            descriptions[card_key] = img.info["Description"]
            sources = json.loads(img.info["Receipts"])
            assert sources
            for name, digest in sources.items():
                assert digest == gvc.verify_receipt_file(rdir / name)["signature_sha256"]

    for entry in result["bundle"].multigpu:
        assert entry.short_name in descriptions["card1"]
        assert f"{entry.diverse_4k_tps:.1f}" in descriptions["card1"]
        assert f"{entry.warm_1u_tps:.1f}" in descriptions["card1"]
    assert "300.4" not in descriptions["card1"], "Derived decode proxy must not replace measured throughput"
    for label in ("4.39×", "30.1", "50.4", "125.4", "131.9", "6/6"):
        assert label in descriptions["card2"]
    assert "PR #35028" not in descriptions["card2"]
    for label in ("5.736", "5.746", "5.751", "BF16-MXFP4", "0.00211"):
        assert label in descriptions["card3"]
    assert "PENDING LIVE RECEIPT" not in descriptions["card3"]
    assert "Full BF16" not in descriptions["card3"]
    for label in ("51.7", "79.4", "136.0", "209.1"):
        assert label in descriptions["card4"]
    assert "MTP-2 ON" not in descriptions["card4"]

    # With no Stage 3 eval receipts present, all 4 panels must remain honestly pending
    panels = result["bundle"].mainstream
    assert len(panels) == 4
    assert all(p.status == "pending" and p.score_pct is None for p in panels)


def test_full_receipt_dir_renders_cleanly_including_two_panel_card2(tmp_path: Path) -> None:
    """Exercise the real docs/receipts bundle (2-panel Card 2 + Stage 3 Card 3 + PRO 6000 Card 1 & 4)."""
    result = gvc.generate_all_v2_cards(RECEIPTS_DIR, tmp_path / "full_out", require_live=True)
    for key in ("card1", "card2", "card3", "card4"):
        audit = result["audits"][key]
        assert audit["overlaps"] == 0
        assert audit["clips"] == 0
        assert (tmp_path / "full_out" / Path(result["outputs"][key]).name).is_file()


def test_autodiscovers_future_rtx3090_and_stage3_eval_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Discover the real RTX 3090 and exercise a Stage 3 result in a layout-only test."""
    rdir = tmp_path / "receipts"
    _copy_required_receipts(rdir)

    # Replay discovery using the real 3090, including a filename-independent lookup.
    receipt = rdir / "vast_rtx3090_24gb_v1_1_receipt.json"
    receipt.unlink()
    assert len(gvc.load_verified_bundle(rdir).multigpu) == 5
    shutil.copy2(RECEIPTS_DIR / receipt.name, rdir / "vast_added_gpu_receipt.json")

    result = gvc.generate_all_v2_cards(rdir, tmp_path / "visuals_v2_6gpu")
    assert len(result["bundle"].multigpu) == 6
    assert "RTX 3090" in [g.short_name for g in result["bundle"].multigpu]
    for card_key in ("card1", "card2", "card3", "card4"):
        assert result["audits"][card_key]["overlaps"] == 0
        assert result["audits"][card_key]["clips"] == 0

    # Keep this schema fixture out of all PNGs, even the temporary ones.
    stage3 = {
        "schema": "chonk-stage3-eval-v1",
        "mode": "live",
        "mainstream_evals": {
            "lcb_v6": {
                "status": "ok",
                "score_pct": 62.3,
                "ci_95": "±3.6% (95% Wilson CI)",
                "summary": "109/175 passed · PRO 6000 96 GB resident",
            }
        },
    }
    stage3["signature_sha256"] = gvc.compute_canonical_signature(stage3)
    (rdir / "stage3_pro6000_eval_receipt.json").write_text(json.dumps(stage3), encoding="utf-8")

    bundle = gvc.load_verified_bundle(rdir)
    panels = {p.key: p for p in bundle.mainstream}
    assert panels["lcb_v6"].status == "verified"
    assert panels["lcb_v6"].score_pct == pytest.approx(62.3)
    assert panels["gpqa"].status == "pending"
    assert panels["terminal_bench"].status == "pending"
    assert panels["deep_swe"].status == "pending"

    def inspect_layout(canvas, path, digests):
        assert "62.3%" in canvas.audit.labels
        assert gvc.PENDING not in canvas.audit.labels
        assert digests["stage3_pro6000_eval_receipt.json"] == stage3["signature_sha256"]
        return canvas.audit.summary()

    # Keep the actual text measurement, collision audit and source selection.
    monkeypatch.setattr(gvc.ImageDraw.ImageDraw, "text", lambda *args, **kwargs: None)
    monkeypatch.setattr(gvc.EditorialCanvas, "save", inspect_layout)
    audit = gvc.render_card3_quality_kld(bundle, tmp_path / "layout-only.png")
    assert audit["overlaps"] == audit["clips"] == 0
    assert not (tmp_path / "layout-only.png").exists()


@pytest.mark.parametrize("mutation", ["bad_count", "bad_slot", "failed_run", "missing_gate", "bad_parity"])
def test_invalid_measurements_never_replace_cards(tmp_path: Path, mutation: str) -> None:
    """A valid digest alone cannot turn unusable measurements into results."""
    rdir = tmp_path / "receipts"
    _copy_required_receipts(rdir)
    path = rdir / "vast_rtx5090_32gb_v1_1_receipt.json"
    if mutation == "missing_gate":
        path = rdir / "rtx3090_v2_dual_kld_receipt.json"
    if mutation == "bad_parity":
        path = next(rdir.glob("vast_qwen*"))
    data = json.loads(path.read_text(encoding="utf-8"))
    if mutation == "missing_gate":
        del data["suites"]["kld"]["max_mean_kld"]
    elif mutation == "bad_parity":
        data["arms"]["fit_mtp"]["samples"]["warm"]["sha256"] = "a" * 64
    elif mutation == "failed_run":
        data["suites"]["short_code"]["status"] = "error"
    else:
        slot = data["suites"]["multiuser_1_2_4_8"]["slots"]["8"]
        if mutation == "bad_count":
            slot["total_tokens"] -= 1
        else:
            slot["timings"][0]["predicted_ms"] = -1
    data["signature_sha256"] = gvc.compute_canonical_signature(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(gvc.ReceiptVerificationError):
        gvc.generate_all_v2_cards(rdir, out)
    assert not list(out.glob("*.png"))


@pytest.mark.parametrize("case", ["unsigned", "missing_mode", "simulated", "dry_run", "boolean", "range"])
def test_unverified_stage3_data_cannot_be_promoted(tmp_path: Path, case: str) -> None:
    rdir = tmp_path / "receipts"
    _copy_required_receipts(rdir)
    entry = {"status": "ok", "score_pct": 100.0}
    data = {"mode": "live", "eval_panels": {"gpqa": entry}}
    if case == "missing_mode":
        del data["mode"]
    elif case == "simulated":
        entry["simulated"] = True
    elif case == "dry_run":
        entry["dry_run"] = True
    elif case == "boolean":
        entry["score_pct"] = True
    elif case == "range":
        entry["score_pct"] = 101
    if case != "unsigned":
        data["signature_sha256"] = gvc.compute_canonical_signature(data)
    (rdir / "stage3_eval_receipt.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(gvc.ReceiptVerificationError):
        gvc.load_verified_bundle(rdir)


def test_live_verification_cannot_be_disabled() -> None:
    with pytest.raises(gvc.ReceiptVerificationError):
        gvc.load_verified_bundle(RECEIPTS_DIR, require_live=False)


def test_palette_keeps_type_and_bars_visible() -> None:
    def luminance(color: str) -> float:
        channels = [c / 255 for c in ImageColor.getrgb(color)]
        linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels]
        return sum(v * w for v, w in zip(linear, (0.2126, 0.7152, 0.0722)))

    def contrast(a: str, b: str) -> float:
        low, high = sorted((luminance(a), luminance(b)))
        return (high + 0.05) / (low + 0.05)

    for palette in (gvc.LIGHT, gvc.DARK):
        for ink in (palette.ink, palette.muted, palette.accent):
            assert contrast(ink, palette.paper) >= 4.5
        for fill in (palette.comparison, palette.stripe):
            assert contrast(fill, palette.paper) >= 3
    assert contrast(gvc.PENDING_INK, gvc.LIGHT.paper) >= 4.5


def test_audit_rejects_collisions_and_cropped_labels() -> None:
    audit = gvc.LayoutAudit("test")
    audit.register((200, 200, 600, 500), "bar")
    with pytest.raises(gvc.LayoutAuditError, match="overlaps"):
        audit.register((250, 400, 500, 600), "label", 42)
    with pytest.raises(gvc.LayoutAuditError, match="clipped"):
        audit.register((250, 0, 500, 80), "label", 42)


def test_late_layout_failure_preserves_existing_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_last_card(*args):
        raise gvc.LayoutAuditError("late layout failure")

    first = tmp_path / "card1_v2_multigpu_scaling.png"
    first.write_bytes(b"previous output")
    monkeypatch.setattr(gvc, "render_card3_quality_kld", fail_last_card)
    with pytest.raises(gvc.LayoutAuditError, match="late layout failure"):
        gvc.generate_all_v2_cards(RECEIPTS_DIR, tmp_path)
    assert list(tmp_path.iterdir()) == [first]
    assert first.read_bytes() == b"previous output"
