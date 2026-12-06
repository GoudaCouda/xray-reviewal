from __future__ import annotations

import math

import numpy as np

from xray_review.models import (
    CropBox,
    DistanceResult,
    LoadedView,
    RatioResult,
    ROIComparisonResult,
    SpacingInfo,
    VHSResult,
)


def measure_distance(
    p1: tuple[float, float],
    p2: tuple[float, float],
    spacing: SpacingInfo,
) -> DistanceResult:
    """Measure Euclidean distance in source pixels and calibrated mm (if spacing exists)."""
    dx = float(p2[0]) - float(p1[0])
    dy = float(p2[1]) - float(p1[1])
    dist_px = math.hypot(dx, dy)

    if spacing.row_mm is not None and spacing.col_mm is not None:
        dist_mm = math.hypot(dx * spacing.col_mm, dy * spacing.row_mm)
        caveat = spacing.magnification_caveat
    else:
        dist_mm = None
        caveat = spacing.magnification_caveat or (
            "No PixelSpacing or ImagerPixelSpacing tag present; distance is in pixels only."
        )

    return DistanceResult(
        p1=(float(p1[0]), float(p1[1])),
        p2=(float(p2[0]), float(p2[1])),
        dx_px=dx,
        dy_px=dy,
        distance_px=dist_px,
        distance_mm=dist_mm,
        spacing_source=spacing.source,
        caveat=caveat,
    )


def measure_ratio(
    num_p1: tuple[float, float],
    num_p2: tuple[float, float],
    den_p1: tuple[float, float],
    den_p2: tuple[float, float],
    spacing: SpacingInfo,
    label: str = "ratio",
) -> RatioResult:
    """Compute a magnification-invariant ratio between two linear segments."""
    num = measure_distance(num_p1, num_p2, spacing)
    den = measure_distance(den_p1, den_p2, spacing)
    if den.distance_px <= 0.0:
        raise ValueError("Denominator segment length must be > 0.")

    if num.distance_mm is not None and den.distance_mm is not None and den.distance_mm > 0.0:
        ratio = num.distance_mm / den.distance_mm
    else:
        ratio = num.distance_px / den.distance_px

    return RatioResult(
        numerator_px=num.distance_px,
        denominator_px=den.distance_px,
        numerator_mm=num.distance_mm,
        denominator_mm=den.distance_mm,
        ratio=ratio,
        label=label,
    )


def _segment_len(p1: tuple[float, float], p2: tuple[float, float], spacing: SpacingInfo) -> float:
    d = measure_distance(p1, p2, spacing)
    return d.distance_mm if d.distance_mm is not None else d.distance_px


def _length_to_vertebral_units(length: float, cumulative_verts: list[float]) -> float:
    if length <= 0.0:
        return 0.0
    for idx in range(1, len(cumulative_verts)):
        if length <= cumulative_verts[idx]:
            prev = cumulative_verts[idx - 1]
            span = cumulative_verts[idx] - prev
            frac = (length - prev) / span if span > 0.0 else 0.0
            return (idx - 1) + frac
    mean_unit = cumulative_verts[-1] / float(len(cumulative_verts) - 1)
    extra = (length - cumulative_verts[-1]) / mean_unit if mean_unit > 0.0 else 0.0
    return (len(cumulative_verts) - 1) + extra


def compute_vhs(
    *,
    long_p1: tuple[float, float],
    long_p2: tuple[float, float],
    short_p1: tuple[float, float],
    short_p2: tuple[float, float],
    spine_points: list[tuple[float, float]],
    spacing: SpacingInfo,
    n_vertebrae: float = 1.0,
) -> VHSResult:
    """Compute Buchanan Vertebral Heart Score (VHS) from cardiac axes and T4+ spine landmarks."""
    if len(spine_points) < 2:
        raise ValueError("spine_points must contain at least 2 landmarks.")

    long_len = _segment_len(long_p1, long_p2, spacing)
    short_len = _segment_len(short_p1, short_p2, spacing)

    if len(spine_points) == 2:
        if n_vertebrae <= 0.0:
            raise ValueError("n_vertebrae must be > 0.")
        span_len = _segment_len(spine_points[0], spine_points[1], spacing)
        unit = span_len / float(n_vertebrae)
        if unit <= 0.0:
            raise ValueError("Reference vertebral span length must be > 0.")
        long_v = long_len / unit
        short_v = short_len / unit
        note = (
            f"Normalized against a {n_vertebrae:g}-vertebra reference span starting at T4; "
            "magnification-invariant."
        )
    else:
        cumulative = [0.0]
        for a, b in zip(spine_points[:-1], spine_points[1:]):
            seg = _segment_len(a, b, spacing)
            if seg <= 0.0:
                raise ValueError("Consecutive spine_points must be distinct.")
            cumulative.append(cumulative[-1] + seg)
        unit = cumulative[1]
        if cumulative[-1] <= 0.0:
            raise ValueError("Total spine landmark arc length must be > 0.")
        long_v = _length_to_vertebral_units(long_len, cumulative)
        short_v = _length_to_vertebral_units(short_len, cumulative)
        note = (
            f"Piecewise Buchanan VHS along {len(spine_points) - 1} thoracic vertebral segments "
            "starting at T4; magnification-invariant."
        )

    return VHSResult(
        long_axis_mm_or_px=long_len,
        short_axis_mm_or_px=short_len,
        t4_vertebra_unit_mm_or_px=unit,
        long_axis_v=long_v,
        short_axis_v=short_v,
        vhs=long_v + short_v,
        method_note=note,
    )


def _roi_summary(pixels: np.ndarray, box: CropBox) -> tuple[CropBox, dict[str, float]]:
    h, w = pixels.shape[:2]
    x0 = max(0, box.x)
    y0 = max(0, box.y)
    x1 = min(w, box.x + box.w)
    y1 = min(h, box.y + box.h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Clamped ROI box is empty for {w}x{h} image: {box}")
    clamped = CropBox(x0, y0, x1 - x0, y1 - y0)
    roi = pixels[y0:y1, x0:x1]
    p25, p50, p75, p90 = np.percentile(roi, [25, 50, 75, 90])
    return clamped, {
        "mean": float(roi.mean()),
        "std": float(roi.std()),
        "p25": float(p25),
        "median": float(p50),
        "p75": float(p75),
        "p90": float(p90),
    }


def compare_rois(
    view: LoadedView,
    box1: CropBox,
    box2: CropBox,
    *,
    label1: str = "roi1",
    label2: str = "roi2",
) -> ROIComparisonResult:
    """Compare raw 16-bit density statistics between two regions of interest (e.g., right vs. left)."""
    c1, s1 = _roi_summary(view.pixels, box1)
    c2, s2 = _roi_summary(view.pixels, box2)
    mean_diff = s2["mean"] - s1["mean"]
    median_diff = s2["median"] - s1["median"]
    p90_diff = s2["p90"] - s1["p90"]
    mean_ratio = (s2["mean"] / s1["mean"]) if abs(s1["mean"]) > 1e-6 else None

    p1 = view.meta.intensity_percentiles.get("p1")
    p99 = view.meta.intensity_percentiles.get("p99")
    if p1 is None or p99 is None:
        p1_f, p99_f = np.percentile(view.pixels, [1, 99])
        p1, p99 = float(p1_f), float(p99_f)
    dynamic_range = max(float(p99) - float(p1), 1.0)
    diff_pct_of_range = (mean_diff / dynamic_range) * 100.0
    pooled_std = math.sqrt((s1["std"] ** 2 + s2["std"] ** 2) / 2.0)
    effect_size = (mean_diff / pooled_std) if pooled_std > 1e-6 else None

    return ROIComparisonResult(
        box1=c1,
        box2=c2,
        label1=label1,
        label2=label2,
        stats1=s1,
        stats2=s2,
        mean_diff=mean_diff,
        median_diff=median_diff,
        p90_diff=p90_diff,
        mean_ratio=mean_ratio,
        bits_stored=view.meta.bits_stored,
        study_dynamic_range=dynamic_range,
        diff_pct_of_range=diff_pct_of_range,
        effect_size=effect_size,
    )
