from __future__ import annotations

import math

import pytest

from xray_review.measurements import compute_vhs, measure_distance, measure_ratio
from xray_review.models import SpacingInfo


def test_anisotropic_and_missing_pixel_spacing():
    # row_mm = 0.2 (Y), col_mm = 0.1 (X) -> delta_x=100 -> 10mm, delta_y=50 -> 10mm -> hypot = sqrt(200)
    aniso = SpacingInfo(row_mm=0.2, col_mm=0.1, source="PixelSpacing", magnification_caveat=None)
    d = measure_distance((10, 20), (110, 70), aniso)
    assert d.distance_mm == pytest.approx(math.hypot(10.0, 10.0))
    assert d.caveat is None

    missing = SpacingInfo(row_mm=None, col_mm=None, source="none", magnification_caveat=None)
    d_none = measure_distance((0, 0), (30, 40), missing)
    assert d_none.distance_px == pytest.approx(50.0)
    assert d_none.distance_mm is None
    assert "spacing" in (d_none.caveat or "").lower()

    ratio = measure_ratio((0, 0), (50, 0), (0, 0), (100, 0), aniso, label="trachea_ratio")
    assert ratio.ratio == pytest.approx(0.5)
    assert ratio.label == "trachea_ratio"


def test_compute_vhs_curved_vertebral_landmarks():
    spacing = SpacingInfo(row_mm=0.139, col_mm=0.139, source="ImagerPixelSpacing", magnification_caveat="mag")
    # 12 vertebral landmarks spaced 100 px apart along X (T4..T15)
    spine = [(float(i * 100), 200.0) for i in range(13)]
    # Long axis = 560 px (5.6 v), Short axis = 420 px (4.2 v) -> VHS = 9.8 v
    res = compute_vhs(
        long_p1=(500, 300),
        long_p2=(500, 860),
        short_p1=(300, 550),
        short_p2=(720, 550),
        spine_points=spine,
        spacing=spacing,
    )
    assert res.long_axis_v == pytest.approx(5.6, abs=0.02)
    assert res.short_axis_v == pytest.approx(4.2, abs=0.02)
    assert res.vhs == pytest.approx(9.8, abs=0.03)


def test_duplicate_vhs_spine_landmarks_raise_value_error():
    spacing = SpacingInfo(row_mm=0.139, col_mm=0.139, source="ImagerPixelSpacing", magnification_caveat="mag")
    with pytest.raises(ValueError, match="distinct"):
        compute_vhs(
            long_p1=(500, 300),
            long_p2=(500, 700),
            short_p1=(300, 500),
            short_p2=(600, 500),
            spine_points=[(100, 200), (100, 200), (200, 200)],
            spacing=spacing,
        )


def test_compare_rois_detects_asymmetric_16bit_density(tmp_path):
    import numpy as np

    from conftest import make_synthetic_dcm
    from xray_review.dicom_io import load_dicom_view
    from xray_review.measurements import compare_rois
    from xray_review.models import CropBox

    img = np.full((120, 160), 22000, dtype=np.uint16)
    img[20:60, 90:130] = 31000  # asymmetric soft-tissue mass on one side
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "asym.dcm", img), cache_dir=tmp_path / "cache")

    cmp_res = compare_rois(view, CropBox(20, 20, 40, 40), CropBox(90, 20, 40, 40), label1="right", label2="left")
    assert cmp_res.label1 == "right" and cmp_res.label2 == "left"
    assert cmp_res.mean_diff == pytest.approx(9000.0)
    assert cmp_res.median_diff == pytest.approx(9000.0)
    assert cmp_res.mean_ratio == pytest.approx(31000.0 / 22000.0, rel=1e-3)
    assert cmp_res.bits_stored == 16
    assert cmp_res.study_dynamic_range > 0.0
    assert cmp_res.diff_pct_of_range == pytest.approx((9000.0 / cmp_res.study_dynamic_range) * 100.0, rel=1e-2)
    assert cmp_res.effect_size is None  # zero std inside both uniform boxes

    # With realistic texture variance, effect_size is finite and positive
    rng = np.random.default_rng(7)
    noisy = rng.normal(22000, 500, size=(120, 160)).clip(1000, 60000).astype(np.uint16)
    noisy[20:60, 90:130] = rng.normal(26000, 500, size=(40, 40)).clip(1000, 60000).astype(np.uint16)
    view_n = load_dicom_view(make_synthetic_dcm(tmp_path / "asym_n.dcm", noisy), cache_dir=tmp_path / "cache")
    cmp_n = compare_rois(view_n, CropBox(20, 20, 40, 40), CropBox(90, 20, 40, 40))
    assert cmp_n.effect_size is not None and cmp_n.effect_size > 5.0
