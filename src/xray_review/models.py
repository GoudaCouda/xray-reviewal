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
    preset: Literal["survey", "bone", "lung", "soft_tissue", "abdomen"] | None = None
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

