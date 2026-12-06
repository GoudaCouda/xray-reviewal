from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pydicom

from xray_review.models import LoadedView, SpacingInfo, ViewMetadata

_PERCENTILE_KEYS = [0, 1, 5, 25, 50, 75, 90, 95, 99, 100]
_CACHE_VERSION = "v2"
_CHART_SUFFIXES = {".md", ".txt", ".pdf", ".json", ".png", ".jpg", ".jpeg", ".webp", ".csv"}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "view"


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        if isinstance(val, (list, tuple)) or hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
            val = next(iter(val))
        return float(val)
    except (TypeError, ValueError, StopIteration):
        return None


def _extract_spacing(ds: pydicom.Dataset) -> SpacingInfo:
    if "PixelSpacing" in ds and ds.PixelSpacing:
        vals = [float(x) for x in ds.PixelSpacing]
        if len(vals) >= 2 and vals[0] > 0 and vals[1] > 0:
            return SpacingInfo(row_mm=vals[0], col_mm=vals[1], source="PixelSpacing", magnification_caveat=None)
    if "ImagerPixelSpacing" in ds and ds.ImagerPixelSpacing:
        vals = [float(x) for x in ds.ImagerPixelSpacing]
        if len(vals) >= 2 and vals[0] > 0 and vals[1] > 0:
            return SpacingInfo(
                row_mm=vals[0],
                col_mm=vals[1],
                source="ImagerPixelSpacing",
                magnification_caveat=(
                    "Detector-plane spacing (ImagerPixelSpacing); true anatomical size is smaller "
                    "due to X-ray beam divergence/magnification."
                ),
            )
    return SpacingInfo(
        row_mm=None,
        col_mm=None,
        source="none",
        magnification_caveat="No PixelSpacing or ImagerPixelSpacing tag present; measurements are in pixels only.",
    )


def _cache_key(dcm_path: Path) -> str:
    st = dcm_path.stat()
    raw = f"{_CACHE_VERSION}|{dcm_path.resolve()}|{st.st_size}|{stat_mtime(st)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def stat_mtime(st: Any) -> int:
    return int(st.st_mtime_ns)


def _meta_to_dict(meta: ViewMetadata) -> dict[str, Any]:
    d = asdict(meta)
    d["dcm_path"] = str(meta.dcm_path)
    return d


def _meta_from_dict(d: dict[str, Any]) -> ViewMetadata:
    spacing = SpacingInfo(**d["spacing"])
    return ViewMetadata(
        view_id=d["view_id"],
        dcm_path=Path(d["dcm_path"]),
        width=int(d["width"]),
        height=int(d["height"]),
        bits_stored=int(d["bits_stored"]),
        photometric=d["photometric"],
        view_name=d["view_name"],
        patient_name=d["patient_name"],
        patient_id=d["patient_id"],
        patient_dob=d["patient_dob"],
        patient_sex=d["patient_sex"],
        patient_weight_kg=d["patient_weight_kg"],
        species=d["species"],
        breed=d.get("breed", ""),
        study_date=d["study_date"],
        kvp=d["kvp"],
        window_center=d["window_center"],
        window_width=d["window_width"],
        spacing=spacing,
        intensity_percentiles={k: float(v) for k, v in d["intensity_percentiles"].items()},
    )


def load_dicom_view(dcm_path: Path, cache_dir: Path = Path(".xray_cache")) -> LoadedView:
    """Decode a DICOM radiograph read-only and cache its standardized float32 pixel array."""
    dcm_path = Path(dcm_path)
    if not dcm_path.is_file():
        raise FileNotFoundError(f"DICOM file not found: {dcm_path}")

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(dcm_path)
    npy_path = cache_dir / f"{key}.npy"
    meta_path = cache_dir / f"{key}.json"

    if npy_path.is_file() and meta_path.is_file():
        meta = _meta_from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
        pixels = np.load(npy_path)
        return LoadedView(meta=meta, pixels=pixels)

    ds = pydicom.dcmread(dcm_path, force=False)
    pixels = ds.pixel_array.astype(np.float32)
    if pixels.ndim == 4:
        pixels = pixels[0]
    if pixels.ndim == 3:
        if pixels.shape[2] in (3, 4):
            pixels = (
                np.float32(0.299) * pixels[:, :, 0]
                + np.float32(0.587) * pixels[:, :, 1]
                + np.float32(0.114) * pixels[:, :, 2]
            )
        else:
            pixels = pixels[0]

    slope = _safe_float(getattr(ds, "RescaleSlope", None))
    intercept = _safe_float(getattr(ds, "RescaleIntercept", None))
    if slope is not None and slope != 1.0:
        pixels = pixels * np.float32(slope)
    if intercept is not None and intercept != 0.0:
        pixels = pixels + np.float32(intercept)

    wc = _safe_float(getattr(ds, "WindowCenter", None))
    ww = _safe_float(getattr(ds, "WindowWidth", None))
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip()
    if photometric == "MONOCHROME1":
        # Invert MONOCHROME1 so higher standardized intensity always means radiopaque/bright bone
        px_sum = float(pixels.max() + pixels.min())
        pixels = np.float32(px_sum) - pixels
        if wc is not None:
            wc = px_sum - wc

    height, width = int(pixels.shape[0]), int(pixels.shape[1])
    view_name = str(
        getattr(ds, "SeriesDescription", "")
        or getattr(ds, "ViewPosition", "")
        or dcm_path.stem
    ).strip()
    instance_num = str(getattr(ds, "InstanceNumber", "") or "").strip()
    prefix = f"{int(instance_num):02d}_" if instance_num.isdigit() else ""
    view_id = f"{prefix}{_slugify(view_name)}"

    pct_vals = np.percentile(pixels, _PERCENTILE_KEYS)
    percentiles = {f"p{k}": float(v) for k, v in zip(_PERCENTILE_KEYS, pct_vals)}

    meta = ViewMetadata(
        view_id=view_id,
        dcm_path=dcm_path.resolve(),
        width=width,
        height=height,
        bits_stored=int(getattr(ds, "BitsStored", 16)),
        photometric=photometric,
        view_name=view_name,
        patient_name=str(getattr(ds, "PatientName", "")).strip(),
        patient_id=str(getattr(ds, "PatientID", "")).strip(),
        patient_dob=str(getattr(ds, "PatientBirthDate", "")).strip(),
        patient_sex=str(getattr(ds, "PatientSex", "")).strip(),
        patient_weight_kg=_safe_float(getattr(ds, "PatientWeight", None)),
        species=str(getattr(ds, "PatientSpeciesDescription", "")).strip(),
        breed=str(getattr(ds, "PatientBreedDescription", "")).strip(),
        study_date=str(getattr(ds, "StudyDate", "")).strip(),
        kvp=_safe_float(getattr(ds, "KVP", None)),
        window_center=wc,
        window_width=ww,
        spacing=_extract_spacing(ds),
        intensity_percentiles=percentiles,
    )

    np.save(npy_path, pixels)
    meta_path.write_text(json.dumps(_meta_to_dict(meta), indent=2), encoding="utf-8")
    return LoadedView(meta=meta, pixels=pixels)


def discover_study(target: Path, chart_path: Path | None = None) -> tuple[list[Path], list[Path]]:
    """Find sorted DICOM files and optional clinical chart files for a study or single DICOM."""
    target = Path(target)
    if target.is_file():
        dcms = [target]
        study_dir = target.parent
    elif target.is_dir():
        dcms = sorted(p for p in target.rglob("*.dcm") if p.is_file())
        study_dir = target
    else:
        raise FileNotFoundError(f"Study or DICOM path not found: {target}")

    chart_candidates: list[Path] = []
    search_roots = [study_dir / "chart", study_dir.parent / "chart"]
    if chart_path is not None:
        cp = Path(chart_path)
        if cp.is_file():
            chart_candidates.append(cp)
        elif cp.is_dir():
            search_roots.insert(0, cp)
        else:
            raise FileNotFoundError(f"Chart path not found: {cp}")

    seen: set[Path] = {p.resolve() for p in chart_candidates}
    for root in search_roots:
        if root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in _CHART_SUFFIXES and p.resolve() not in seen:
                    seen.add(p.resolve())
                    chart_candidates.append(p)

    return dcms, chart_candidates
