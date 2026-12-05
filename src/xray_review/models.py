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
