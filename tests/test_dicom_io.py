from __future__ import annotations

import numpy as np
import pytest

from conftest import make_synthetic_dcm
from xray_review.dicom_io import discover_study, load_dicom_view


def test_load_dicom_view_caches_and_never_touches_source(tmp_path):
    arr = np.linspace(1000, 50000, 120 * 160, dtype=np.uint16).reshape(120, 160)
    dcm = make_synthetic_dcm(tmp_path / "study" / "v1.dcm", arr)
    before_bytes = dcm.read_bytes()
    cache_dir = tmp_path / ".xray_cache"

    loaded1 = load_dicom_view(dcm, cache_dir=cache_dir)
    assert loaded1.pixels.shape == (120, 160)
    assert loaded1.meta.width == 160 and loaded1.meta.height == 120
    assert loaded1.meta.spacing.source == "ImagerPixelSpacing"
    assert loaded1.meta.spacing.row_mm == pytest.approx(0.139)
    assert "magnification" in (loaded1.meta.spacing.magnification_caveat or "").lower()
    assert any(cache_dir.glob("*.npy"))
    assert dcm.read_bytes() == before_bytes

    loaded2 = load_dicom_view(dcm, cache_dir=cache_dir)
    np.testing.assert_allclose(loaded1.pixels, loaded2.pixels)


def test_monochrome1_normalized_to_bright_bone(tmp_path):
    # In MONOCHROME1, low raw values = dense bone; loader must invert so bone has higher standardized intensity
    raw = np.array([[100, 40000]], dtype=np.uint16)
    dcm = make_synthetic_dcm(tmp_path / "m1.dcm", raw, photometric="MONOCHROME1")
    loaded = load_dicom_view(dcm, cache_dir=tmp_path / "cache")
    assert loaded.pixels[0, 0] > loaded.pixels[0, 1]


def test_discover_study_finds_parent_and_study_charts(tmp_path):
    patient_dir = tmp_path / "xrays" / "Tootsie"
    study_dir = patient_dir / "20261205"
    make_synthetic_dcm(study_dir / "a.dcm", np.zeros((32, 32), dtype=np.uint16))
    (patient_dir / "chart").mkdir(parents=True)
    chart_pdf = patient_dir / "chart" / "labs.pdf"
    chart_pdf.write_bytes(b"%PDF-1.4")
    dcms, charts = discover_study(study_dir)
    assert len(dcms) == 1
    assert chart_pdf in charts
