from __future__ import annotations

import numpy as np
from PIL import Image

from conftest import make_synthetic_dcm
from xray_review.annotations import render_annotated_figure, render_side_by_side
from xray_review.dicom_io import load_dicom_view
from xray_review.models import AnnotationSpec, CropBox, RenderParams


def test_circle_and_caliper_map_source_coords_onto_crop(tmp_path):
    img = np.full((300, 400), 20000, dtype=np.uint16)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "a.dcm", img), cache_dir=tmp_path / "cache")
    crop = CropBox(100, 50, 200, 200)
    # Circle centered at source (200, 150) -> center of the 200x200 crop at (100, 100), radius 40
    out = tmp_path / "annotated.png"
    render_annotated_figure(
        view,
        out,
        RenderParams(crop=crop, window_center=20000, window_width=10000, zoom=1.0, grid=True),
        annotations=[
            AnnotationSpec(kind="circle", points=[(200, 150)], radius=40, color="#FF3366", text="Nodule?"),
            AnnotationSpec(kind="caliper", points=[(140, 180), (260, 180)], color="#00E5FF"),
        ],
        scale_bar_mm=10.0,
    )
    arr = np.asarray(Image.open(out).convert("RGB"))
    # Grid was forced off -> exact crop dimensions 200x200
    assert arr.shape == (200, 200, 3)
    # Top of circle at crop (x=100, y=150-50-40=60) has strong red channel from #FF3366 stroke
    assert arr[60, 100, 0] > 180 and arr[60, 100, 0] > arr[60, 100, 1] + 50


def test_annotation_partially_outside_crop_clips_cleanly(tmp_path):
    img = np.full((200, 200), 25000, dtype=np.uint16)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "clip.dcm", img), cache_dir=tmp_path / "cache")
    out = tmp_path / "edge.png"
    render_annotated_figure(
        view,
        out,
        RenderParams(crop=CropBox(50, 50, 100, 100)),
        annotations=[
            AnnotationSpec(kind="circle", points=[(55, 55)], radius=30, text="Edge finding"),
            AnnotationSpec(kind="arrow", points=[(10, 10), (70, 70)], text="From outside"),
        ],
    )
    assert out.exists()
    assert Image.open(out).size == (100, 100)


def test_side_by_side_panel_builder(tmp_path):
    p1, p2 = tmp_path / "p1.png", tmp_path / "p2.png"
    Image.new("RGB", (200, 150), (30, 30, 30)).save(p1)
    Image.new("RGB", (300, 300), (80, 80, 80)).save(p2)
    out = render_side_by_side([(p1, "Standard"), (p2, "CLAHE + Bone")], tmp_path / "combo.png")
    w, h = Image.open(out).size
    assert w > 400 and h >= 300


def test_malformed_annotation_raises_value_error(tmp_path):
    import pytest

    img = np.full((120, 120), 20000, dtype=np.uint16)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "bad.dcm", img), cache_dir=tmp_path / "cache")
    with pytest.raises(ValueError):
        render_annotated_figure(
            view,
            tmp_path / "out.png",
            RenderParams(),
            [AnnotationSpec(kind="circle", points=[(50, 50)], radius=-10)],
        )
    with pytest.raises(ValueError):
        render_annotated_figure(
            view,
            tmp_path / "out2.png",
            RenderParams(),
            [AnnotationSpec(kind="box", points=[(50, 50)])],
        )


def test_render_citation_figure_auto_crops_with_overview_locator(tmp_path):
    from xray_review.annotations import render_citation_figure

    img = np.full((300, 400), 22000, dtype=np.uint16)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "cite.dcm", img), cache_dir=tmp_path / "cache")
    out = tmp_path / "cite_c1.png"
    res = render_citation_figure(
        view,
        out,
        RenderParams(preset="soft_tissue"),
        [AnnotationSpec(kind="circle", points=[(200, 150)], radius=20, text="Spot")],
        cite_id="C1",
        inset=True,
        scale_bar_mm=5.0,
    )
    assert out.exists()
    assert res.source_crop.w < 400 and res.source_crop.h < 300
    assert res.source_crop.x < 200 < res.source_crop.x + res.source_crop.w
    assert res.source_crop.y < 150 < res.source_crop.y + res.source_crop.h
    w, h = Image.open(out).size
    # Side-by-side overview locator + zoomed detail is wider than the detail crop alone
    assert w > res.source_crop.w * 1.5 and h > 0


def test_annotation_typography_scales_with_large_crop(tmp_path):
    from xray_review.annotations import _annotation_scale

    assert _annotation_scale(400, 300) == 1.0
    assert _annotation_scale(1800, 1500) >= 2.0

    img = np.full((1500, 1800), 22000, dtype=np.uint16)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "big.dcm", img), cache_dir=tmp_path / "cache")
    out = tmp_path / "big_ann.png"
    res = render_annotated_figure(
        view,
        out,
        RenderParams(preset="soft_tissue", max_dim=1800),
        [AnnotationSpec(kind="circle", points=[(900, 750)], radius=120, text="Scaled Label")],
        scale_bar_mm=20.0,
    )
    assert out.exists() and res.image_width == 1800
