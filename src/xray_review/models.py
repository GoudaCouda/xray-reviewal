from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class SpacingInfo:
    """Pixel spacing metadata and radiographic magnification caveat."""

    row_mm: float | None
    col_mm: float | None
    source: Literal["PixelSpacing", "ImagerPixelSpacing", "none"]
    magnification_caveat: str | None = None


@dataclass(frozen=True)
class ViewMetadata:
    """Standardized DICOM metadata for a single projection radiograph."""

    view_id: str
    dcm_path: Path
    width: int
    height: int
    bits_stored: int
    photometric: str
    view_name: str
    patient_name: str
    patient_id: str
    patient_dob: str
    patient_sex: str
    patient_weight_kg: float | None
    species: str
    study_date: str
    kvp: float | None
    window_center: float | None
    window_width: float | None
    spacing: SpacingInfo
    intensity_percentiles: dict[str, float] = field(default_factory=dict)
    breed: str = ""


@dataclass
class LoadedView:
    """Decoded 16-bit standardized pixel array paired with view metadata."""

    meta: ViewMetadata
    pixels: np.ndarray


@dataclass(frozen=True)
class CropBox:
    """Axis-aligned crop region in full-resolution source DICOM pixel coordinates."""

    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class RenderParams:
    """Parameters controlling 16-bit windowing, enhancement, zoom, and coordinate grid."""

    crop: CropBox | None = None
    window_center: float | None = None
    window_width: float | None = None
    pmin: float | None = None
    pmax: float | None = None
    preset: Literal["survey", "bone", "lung", "soft_tissue", "abdomen", "mediastinum"] | None = None
    clahe_clip: float = 0.0
    clahe_grid: int = 8
    gamma: float = 1.0
    invert: bool = False
    colormap: Literal["none", "bone", "inferno", "viridis", "turbo"] = "none"
    zoom: float = 1.0
    max_dim: int | None = 2200
    grid: bool = False
    grid_step: int | None = None


@dataclass(frozen=True)
class ROIStats:
    """Raw 16-bit standardized intensity statistics inside the rendered crop."""

    crop: CropBox
    min: float
    max: float
    mean: float
    std: float
    percentiles: dict[str, float]
    effective_window_center: float
    effective_window_width: float
    bits_stored: int = 16
    window_low: float = 0.0
    window_high: float = 0.0
    effective_gamma: float = 1.0
    clipped_black_pct: float = 0.0
    clipped_white_pct: float = 0.0


@dataclass(frozen=True)
class RenderResult:
    """Metadata describing a rendered lossless PNG and its source-coordinate mapping."""

    output_path: Path
    source_crop: CropBox
    image_width: int
    image_height: int
    canvas_offset_x: int
    canvas_offset_y: int
    scale_x: float
    scale_y: float
    roi_stats: ROIStats


@dataclass(frozen=True)
class DistanceResult:
    """Point-to-point radiographic measurement in pixels and detector-plane mm."""

    p1: tuple[float, float]
    p2: tuple[float, float]
    dx_px: float
    dy_px: float
    distance_px: float
    distance_mm: float | None
    spacing_source: str
    caveat: str | None


@dataclass(frozen=True)
class RatioResult:
    """Magnification-invariant ratio between two linear measurements."""

    numerator_px: float
    denominator_px: float
    numerator_mm: float | None
    denominator_mm: float | None
    ratio: float
    label: str


@dataclass(frozen=True)
class VHSResult:
    """Buchanan Vertebral Heart Score (VHS) expressed in thoracic vertebral body units."""

    long_axis_mm_or_px: float
    short_axis_mm_or_px: float
    t4_vertebra_unit_mm_or_px: float
    long_axis_v: float
    short_axis_v: float
    vhs: float
    method_note: str


@dataclass(frozen=True)
class ROIComparisonResult:
    """Raw 16-bit intensity comparison between two source-pixel regions of interest."""

    box1: CropBox
    box2: CropBox
    label1: str
    label2: str
    stats1: dict[str, float]
    stats2: dict[str, float]
    mean_diff: float
    median_diff: float
    p90_diff: float
    mean_ratio: float | None
    bits_stored: int = 16
    study_dynamic_range: float = 0.0
    diff_pct_of_range: float = 0.0
    effect_size: float | None = None


@dataclass(frozen=True)
class AnnotationSpec:
    """Publication annotation overlay defined in full-resolution source DICOM coordinates."""

    kind: Literal["circle", "ellipse", "box", "arrow", "caliper", "label"]
    points: list[tuple[float, float]]
    radius: float | None = None
    rx: float | None = None
    ry: float | None = None
    text: str | None = None
    color: str = "#00E5FF"
    thickness: int = 3



