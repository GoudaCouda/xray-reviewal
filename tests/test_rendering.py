from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from conftest import make_synthetic_dcm
from xray_review.dicom_io import load_dicom_view
from xray_review.models import CropBox, RenderParams
from xray_review.rendering import render_dicom_view, render_view_to_array


def test_roi_windowing_ignores_outside_collimator_and_marker_extremes(tmp_path):
    # Background border = 16000, soft tissue ROI (40..120, 40..120) = 24000..26000, lead marker at (10,10) = 65000
    img = np.full((160, 160), 16000, dtype=np.uint16)
    yy, xx = np.meshgrid(np.linspace(24000, 26000, 80), np.linspace(24000, 26000, 80), indexing="ij")
    img[40:120, 40:120] = ((yy + xx) / 2).astype(np.uint16)
    img[5:15, 5:15] = 65000
    dcm = make_synthetic_dcm(tmp_path / "collimated.dcm", img)
    view = load_dicom_view(dcm, cache_dir=tmp_path / "cache")

    out_png = tmp_path / "roi.png"
    res = render_dicom_view(
        view,
        out_png,
        RenderParams(crop=CropBox(40, 40, 80, 80), preset="soft_tissue", grid=False),
    )
    rendered = np.asarray(Image.open(out_png).convert("L"))
    # Dynamic range inside crop must span wide 8-bit contrast (>150 gray levels), not crushed by 16000/65000 outside
    assert int(rendered.max()) - int(rendered.min()) > 150
    assert res.source_crop == CropBox(40, 40, 80, 80)


def test_crop_clamps_out_of_bounds_preserving_source_coords(tmp_path):
    img = np.arange(100 * 120, dtype=np.uint16).reshape(100, 120)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "c.dcm", img), cache_dir=tmp_path / "cache")
    res = render_dicom_view(
        view,
        tmp_path / "clamped.png",
        RenderParams(crop=CropBox(-20, 70, 80, 90), grid=True),
    )
    assert res.source_crop == CropBox(0, 70, 60, 30)
    assert (tmp_path / "clamped.png").exists()
    # Grid margins add top/left ruler gutters while recording exact canvas_offset
    assert res.canvas_offset_x > 0 and res.canvas_offset_y > 0


def test_clahe_invert_and_empty_crop_error(tmp_path):
    img = np.linspace(18000, 42000, 100 * 100, dtype=np.uint16).reshape(100, 100)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "x.dcm", img), cache_dir=tmp_path / "cache")
    normal, *_ = render_view_to_array(view, RenderParams(preset="bone", clahe_clip=2.0, invert=False))
    inv, *_ = render_view_to_array(view, RenderParams(preset="bone", clahe_clip=2.0, invert=True))
    assert normal[0, 0, 0] < normal[-1, -1, 0]
    assert inv[0, 0, 0] > inv[-1, -1, 0]

    with pytest.raises(ValueError, match="empty"):
        render_view_to_array(view, RenderParams(crop=CropBox(500, 500, 50, 50)))


def test_noisy_air_plateau_excluded_without_trimming_tight_crop(tmp_path):
    rng = np.random.default_rng(42)
    # 50% noisy air (16000..18500), 48% anatomy (24000..44000), 2% bright marker (56000)
    img = rng.integers(16000, 18500, size=(200, 200), dtype=np.uint16)
    img[40:160, 40:170] = rng.integers(24000, 44000, size=(120, 130), dtype=np.uint16)
    img[10:20, 10:20] = 56000
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "air.dcm", img), cache_dir=tmp_path / "cache")

    _, _, stats_bone, _, _ = render_view_to_array(view, RenderParams(preset="bone"))
    # Bone preset must anchor in anatomy (>= 24000), not in the 16k..18.5k air plateau
    assert stats_bone.effective_window_center >= 24000.0

    # Tight pure-anatomy crop should NOT drop its lowest 5% real tissue pixels
    tight_crop = CropBox(50, 50, 100, 100)
    _, _, stats_lung, _, _ = render_view_to_array(view, RenderParams(crop=tight_crop, preset="lung"))
    roi = view.pixels[50:150, 50:150]
    expected_low, expected_high = np.percentile(roi, [2.0, 92.0])
    assert stats_lung.effective_window_center == pytest.approx((expected_low + expected_high) / 2.0, rel=0.05)


def test_partial_window_and_zero_max_dim_handling(tmp_path):
    img = np.linspace(18000, 42000, 80 * 100, dtype=np.uint16).reshape(80, 100)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "p.dcm", img), cache_dir=tmp_path / "cache")

    with pytest.raises(ValueError, match="window_center"):
        render_view_to_array(view, RenderParams(window_center=30000.0))
    with pytest.raises(ValueError, match="pmin"):
        render_view_to_array(view, RenderParams(pmin=5.0))

    rgb, *_ = render_view_to_array(view, RenderParams(max_dim=0))
    assert rgb.shape == (80, 100, 3)


def test_render_window_sweep_creates_2x2_contact_sheet(tmp_path):
    from xray_review.rendering import render_window_sweep

    img = np.linspace(16000, 48000, 160 * 200, dtype=np.uint16).reshape(160, 200)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "sw.dcm", img), cache_dir=tmp_path / "cache")
    out = tmp_path / "sweep.png"
    res = render_window_sweep(view, out, crop=CropBox(20, 20, 80, 60), grid=True)
    assert out.exists()
    w, h = Image.open(out).size
    assert w > 160 and h > 120
    assert res.source_crop == CropBox(20, 20, 80, 60)


def test_lung_preset_preserves_dense_obscured_zone_without_clipping(tmp_path):
    # Aerated lung (20000..30000, 65% of pixels) + dense obscured retrodiaphragmatic zone (34000..40000, 25%) + bone (46000, 10%)
    img = np.full((100, 100), 25000, dtype=np.uint16)
    img[:65, :] = np.linspace(20000, 30000, 65 * 100, dtype=np.uint16).reshape(65, 100)
    img[65:90, :50] = 35000  # background obscured soft tissue
    img[65:90, 50:] = 39500  # 30mm mass inside obscured retrodiaphragmatic zone
    img[90:, :] = 46000  # bone
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "obscured.dcm", img), cache_dir=tmp_path / "cache")

    rgb_lung, *_ = render_view_to_array(view, RenderParams(preset="lung"))
    # Mass (39500) vs surrounding retrodiaphragmatic soft tissue (35000) must NOT both clip to 255!
    bg_val = int(rgb_lung[75, 25, 0])
    mass_val = int(rgb_lung[75, 75, 0])
    assert mass_val - bg_val >= 15 and bg_val < 245

    rgb_med, *_ = render_view_to_array(view, RenderParams(preset="mediastinum"))
    assert int(rgb_med[75, 75, 0]) - int(rgb_med[75, 25, 0]) >= 25


def test_render_foreground_tiles_trims_air_and_covers_with_overlap(tmp_path):
    from xray_review.rendering import render_foreground_tiles

    # 200x300 frame with dark air border (16000) and foreground body at x=60..240, y=40..160
    img = np.full((200, 300), 16000, dtype=np.uint16)
    img[40:160, 60:240] = np.linspace(26000, 42000, 120 * 180, dtype=np.uint16).reshape(120, 180)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "tile.dcm", img), cache_dir=tmp_path / "cache")

    results = render_foreground_tiles(view, tmp_path / "tiles", rows=2, cols=2, overlap=0.15, preset="mediastinum")
    assert len(results) == 4
    for r in results:
        assert r.output_path.exists()
    # Leftmost tile should start near trimmed foreground x=60 (not x=0)
    assert min(r.source_crop.x for r in results) >= 40
    # Adjacent horizontal tiles must overlap in source X
    t0, t1 = results[0].source_crop, results[1].source_crop
    assert t0.x + t0.w > t1.x


def test_roi_stats_reports_clipping_and_window_bounds(tmp_path):
    img = np.linspace(10000, 50000, 100 * 100, dtype=np.uint16).reshape(100, 100)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "clip_stats.dcm", img), cache_dir=tmp_path / "cache")
    _, _, stats, _, _ = render_view_to_array(view, RenderParams(pmin=20.0, pmax=75.0))
    assert stats.bits_stored == 16
    assert stats.window_low < stats.window_high
    assert stats.clipped_black_pct == pytest.approx(20.0, abs=2.0)
    assert stats.clipped_white_pct == pytest.approx(25.0, abs=2.0)
    assert "p90" in stats.percentiles
    assert stats.effective_gamma == pytest.approx(1.0)
