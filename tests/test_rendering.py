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
