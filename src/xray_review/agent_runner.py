from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from openai import OpenAI

from xray_review.annotations import (
    _auto_crop_for_annotations,
    render_annotated_figure,
    render_citation_figure,
    render_side_by_side,
)
from xray_review.dicom_io import discover_study, load_dicom_view
from xray_review.measurements import compare_rois, compute_vhs, measure_distance, measure_ratio
from xray_review.models import AnnotationSpec, CropBox, RenderParams
from xray_review.rendering import render_dicom_view, render_foreground_tiles, render_window_sweep
from xray_review.reporting import build_html_report

_SYSTEM_PROMPT = """You are an independent diagnostic-style radiology review agent examining projection DICOM radiographs (veterinary or human). You have NO prior context about this study beyond what you extract from the DICOM files, optional clinical charts, and the images you render.

How this environment works:
- Source `.dcm` files are strictly read-only high-bit-depth masters (`8-bit` to `16-bit`). Never attempt to modify them. Every render, crop, sweep, measurement, citation, and annotation is computed fresh from the cached raw pixel array so no contrast information is lost.
- Unified coordinate system: Every `[x, y, w, h]` crop, measurement point, citation, and annotation uses **full-resolution source DICOM pixel coordinates** (`0..width`, `0..height`, top-left `(0, 0)`). Working renders include border coordinate rulers showing exact global source `(x, y)` coordinates—even when zoomed into a small crop—so you can read coordinates straight off the grid without offset math.
- Reading contrast & clipping telemetry (`roi_stats`): Every `render_view` / `sweep_view` / `tile_view` returns `bits_stored`, `window_low`, `window_high`, `clipped_black_pct`, `clipped_white_pct`, and `percentiles` (`p1..p99`) for the requested crop. Use these numbers directly: if `clipped_white_pct` or `clipped_black_pct` is high, structures outside `[window_low, window_high]` are saturated pure white or pure black in that PNG—inspect the `percentiles` band and re-crop or adjust `--wc`/`--ww` or `--pmin`/`--pmax` to bring those hidden densities into mid-gray.
- Controlling image token cost (`detail`): `inspect_study`, `render_view`, `sweep_view`, and `tile_view` accept an optional `detail` (`"low"` or `"high"`). Use `detail: "low"` (~512px) when you just want to verify a crop's framing or browse foreground `tile_view` panels before inspecting regions of interest at `detail: "high"`.
- Objective ROI comparison (`compare_rois`): Compares raw pixel intensity between two regions (`box1` vs `box2`) and returns `bits_stored`, `diff_pct_of_range` (normalized against full-study `p99 - p1`), and `effect_size` (difference divided by pooled standard deviation). Remember that mild patient rotation/obliquity or rib/fat overlap can create real intensity differences without pathology, so treat ROI metrics as supporting evidence alongside orthogonal-view anatomy.
- Measurements & magnification: When `spacing.source == "ImagerPixelSpacing"` (detector-plane), note that millimeter sizes overestimate true anatomy due to beam divergence, and pair linear sizes with magnification-invariant ratios (such as Buchanan VHS, cardiothoracic ratio, or organ-to-vertebra ratios).
- Clinical reasoning & uncertainty: Keep an open, balanced differential. Note normal anatomical variants, conformation/breed/age context (when available in DICOM tags or charts), and 2D projection limits honestly—neither dismissing localized opacities with secondary structural signs as artifact without weighing alternatives, nor elevating single-view/normal structures into disease.
- Visual verification & reporting: Visually inspect every generated image (including your final `cite_finding` / `annotate_view` figures) before writing `report.md` (linking `figures/<filename>`) and compiling `report.html` via `write_and_compile_report`.
"""

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class ReviewRunConfig:
    """Configuration for a standalone OpenAI / OpenAI-compatible API review run."""

    study_path: Path
    out_dir: Path
    session_dir: Path
    cache_dir: Path = Path(".xray_cache")
    chart_path: Path | None = None
    model: str = "gpt-4o"
    api_key: str | None = None
    base_url: str | None = None
    reasoning_effort: str | None = None
    image_detail: Literal["auto", "low", "high"] = "high"
    prompt_extra: str | None = None


@dataclass
class ReviewRunResult:
    """Summary returned when the uncapped API review loop finishes."""

    report_md: Path | None
    report_html: Path | None
    final_message: str
    turns: int
    usage: dict[str, int] = field(default_factory=dict)


def _safe_join(root: Path, filename: str) -> Path:
    root_res = root.resolve()
    candidate = (root_res / filename).resolve()
    if not candidate.is_relative_to(root_res):
        raise ValueError(f"Output path escapes allowed directory: {filename!r}")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def _encode_image_data_url(img_path: Path) -> str:
    mime, _ = mimetypes.guess_type(img_path.name)
    mime = mime or "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _parse_annotation_specs(raw_specs: list[dict[str, Any]]) -> list[AnnotationSpec]:
    specs: list[AnnotationSpec] = []
    for obj in raw_specs:
        specs.append(
            AnnotationSpec(
                kind=obj["kind"],
                points=[(float(pt[0]), float(pt[1])) for pt in obj["points"]],
                radius=float(obj["radius"]) if obj.get("radius") is not None else None,
                rx=float(obj["rx"]) if obj.get("rx") is not None else None,
                ry=float(obj["ry"]) if obj.get("ry") is not None else None,
                text=obj.get("text"),
                color=obj.get("color", "#00E5FF"),
                thickness=int(obj.get("thickness", 3)),
            )
        )
    return specs


def _tool_schemas() -> list[dict[str, Any]]:
    ann_item = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["circle", "ellipse", "box", "arrow", "caliper", "label"]},
            "points": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
            },
            "radius": {"type": "number"},
            "rx": {"type": "number"},
            "ry": {"type": "number"},
            "text": {"type": "string"},
            "color": {"type": "string"},
            "thickness": {"type": "integer"},
        },
        "required": ["kind", "points"],
    }
    crop_schema = {
        "type": "array",
        "items": {"type": "integer"},
        "minItems": 4,
        "maxItems": 4,
        "description": "Source DICOM pixel crop [x, y, w, h].",
    }

    return [
        {
            "type": "function",
            "function": {
                "name": "inspect_study",
                "description": "Inspect DICOM metadata, spacing, percentiles, discovered chart files, and render gridded full-study survey PNGs.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "render_survey": {"type": "boolean", "default": True},
                        "detail": {"type": "string", "enum": ["low", "high"], "description": "Vision detail for survey PNGs."},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "render_view",
                "description": "Render a 16-bit DICOM crop or full view to a gridded working PNG.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dcm_path": {"type": "string"},
                        "filename": {"type": "string", "description": "Filename inside session work directory."},
                        "crop": crop_schema,
                        "preset": {"type": "string", "enum": ["survey", "bone", "lung", "soft_tissue", "abdomen", "mediastinum"]},
                        "wc": {"type": "number"},
                        "ww": {"type": "number"},
                        "pmin": {"type": "number"},
                        "pmax": {"type": "number"},
                        "clahe": {"type": "number", "default": 0.0},
                        "gamma": {"type": "number", "default": 1.0},
                        "invert": {"type": "boolean", "default": False},
                        "colormap": {"type": "string", "enum": ["none", "bone", "inferno", "viridis", "turbo"], "default": "none"},
                        "zoom": {"type": "number", "default": 1.0},
                        "grid": {"type": "boolean", "default": True},
                        "grid_step": {"type": "integer"},
                        "detail": {"type": "string", "enum": ["low", "high"], "description": "Use 'low' for cheap crop-framing checks, 'high' for detailed reading."},
                    },
                    "required": ["dcm_path", "filename"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "sweep_view",
                "description": "Render a 2x2 multi-window contact sheet (soft_tissue, lung, bone, inverted) from the 16-bit source.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dcm_path": {"type": "string"},
                        "filename": {"type": "string"},
                        "crop": crop_schema,
                        "clahe": {"type": "number", "default": 0.0},
                        "zoom": {"type": "number", "default": 1.0},
                        "grid": {"type": "boolean", "default": True},
                        "detail": {"type": "string", "enum": ["low", "high"]},
                    },
                    "required": ["dcm_path", "filename"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "measure_view",
                "description": "Measure calibrated distance, two-segment ratio, and/or Buchanan VHS, optionally rendering a visual preview PNG.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dcm_path": {"type": "string"},
                        "p1": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "p2": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "den_p1": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "den_p2": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "label": {"type": "string", "default": "ratio"},
                        "vhs_long": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "vhs_short": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "vhs_spine": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        },
                        "vhs_vertebrae": {"type": "number", "default": 1.0},
                        "preview_filename": {"type": "string", "description": "Optional preview PNG filename in session work dir."},
                    },
                    "required": ["dcm_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cite_finding",
                "description": "Render an auto-cropped visual citation figure (overview locator + zoomed annotated detail) into report figures/.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dcm_path": {"type": "string"},
                        "filename": {"type": "string", "description": "Output PNG filename inside report figures/ directory."},
                        "targets": {"type": "array", "items": ann_item, "minItems": 1},
                        "crop": crop_schema,
                        "preset": {"type": "string", "enum": ["survey", "bone", "lung", "soft_tissue", "abdomen", "mediastinum"], "default": "soft_tissue"},
                        "clahe": {"type": "number", "default": 0.0},
                        "invert": {"type": "boolean", "default": False},
                        "zoom": {"type": "number", "default": 1.5},
                        "cite_id": {"type": "string"},
                        "pad": {"type": "number", "default": 3.5},
                        "inset": {"type": "boolean", "default": True},
                        "scale_bar_mm": {"type": "number"},
                    },
                    "required": ["dcm_path", "filename", "targets"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "annotate_view",
                "description": "Render a clean annotated figure (or side-by-side multi-panel composite) into report figures/.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dcm_path": {"type": "string"},
                        "filename": {"type": "string"},
                        "crop": crop_schema,
                        "preset": {"type": "string", "enum": ["survey", "bone", "lung", "soft_tissue", "abdomen", "mediastinum"]},
                        "clahe": {"type": "number", "default": 0.0},
                        "invert": {"type": "boolean", "default": False},
                        "zoom": {"type": "number", "default": 1.0},
                        "annotations": {"type": "array", "items": ann_item},
                        "scale_bar_mm": {"type": "number"},
                        "title": {"type": "string"},
                        "panels": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}, "caption": {"type": "string"}},
                                "required": ["path", "caption"],
                            },
                        },
                    },
                    "required": ["filename"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_chart_file",
                "description": "Read a discovered clinical chart file (text/markdown/json or image).",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "tile_view",
                "description": "Trim dark air margins and slice foreground anatomy into overlapping gridded tiles to avoid skipping regions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dcm_path": {"type": "string"},
                        "subdir": {"type": "string", "description": "Subdirectory inside session work dir."},
                        "rows": {"type": "integer", "default": 2},
                        "cols": {"type": "integer", "default": 2},
                        "overlap": {"type": "number", "default": 0.15},
                        "preset": {"type": "string", "enum": ["survey", "bone", "lung", "soft_tissue", "abdomen", "mediastinum"], "default": "soft_tissue"},
                        "invert": {"type": "boolean", "default": False},
                        "detail": {"type": "string", "enum": ["low", "high"], "description": "Use 'low' to scan tiles cheaply before zooming into targets at 'high'."},
                    },
                    "required": ["dcm_path", "subdir"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compare_rois",
                "description": "Compare raw 16-bit density statistics between two symmetric boxes (e.g., right vs. left) to check asymmetry objectively.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dcm_path": {"type": "string"},
                        "box1": crop_schema,
                        "box2": crop_schema,
                        "label1": {"type": "string", "default": "roi1"},
                        "label2": {"type": "string", "default": "roi2"},
                        "preview_filename": {"type": "string"},
                    },
                    "required": ["dcm_path", "box1", "box2"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_and_compile_report",
                "description": "Write report.md inside the report output directory and compile self-contained report.html.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "markdown": {"type": "string"},
                        "title": {"type": "string"},
                    },
                    "required": ["markdown"],
                },
            },
        },
    ]


def _execute_tool(
    name: str,
    args: dict[str, Any],
    cfg: ReviewRunConfig,
    allowed_charts: set[Path],
    state: dict[str, Any],
    *,
    figures_root: Path | None = None,
) -> tuple[dict[str, Any], list[tuple[str, Path, str | None]]]:
    work_dir = cfg.session_dir / "work"
    survey_dir = cfg.session_dir / "survey"
    figures_dir = figures_root if figures_root is not None else (cfg.out_dir / "figures")
    images_to_attach: list[tuple[str, Path, str | None]] = []
    req_detail: str | None = args.get("detail") if args.get("detail") in ("low", "high") else None

    if name == "inspect_study":
        dcms, charts = discover_study(cfg.study_path, chart_path=cfg.chart_path)
        for c in charts:
            allowed_charts.add(c.resolve())
        views_out: list[dict[str, Any]] = []
        patient_summary: dict[str, Any] = {}
        render_survey = bool(args.get("render_survey", True))
        for idx, dcm_path in enumerate(dcms, start=1):
            loaded = load_dicom_view(dcm_path, cache_dir=cfg.cache_dir)
            meta = loaded.meta
            if not patient_summary:
                patient_summary = {
                    "patient_name": meta.patient_name,
                    "patient_id": meta.patient_id,
                    "patient_dob": meta.patient_dob,
                    "patient_sex": meta.patient_sex,
                    "patient_weight_kg": meta.patient_weight_kg,
                    "species": meta.species,
                    "breed": meta.breed,
                    "study_date": meta.study_date,
                }
            survey_png: str | None = None
            if render_survey:
                clean_id = re.sub(r"^\d+_", "", meta.view_id)
                png_path = _safe_join(survey_dir, f"{idx:02d}_{clean_id}.png")
                render_dicom_view(loaded, png_path, RenderParams(preset="survey", grid=True))
                survey_png = str(png_path)
                images_to_attach.append((f"Survey {meta.view_name} ({png_path.name})", png_path, req_detail))
            views_out.append(
                {
                    "view_id": meta.view_id,
                    "view_name": meta.view_name,
                    "dcm_path": str(meta.dcm_path),
                    "width": meta.width,
                    "height": meta.height,
                    "kvp": meta.kvp,
                    "spacing": asdict(meta.spacing),
                    "intensity_percentiles": meta.intensity_percentiles,
                    "survey_png": survey_png,
                }
            )
        return (
            {
                "patient": patient_summary,
                "views": views_out,
                "discovered_charts": [str(c) for c in charts],
            },
            images_to_attach,
        )

    if name == "render_view":
        out_path = _safe_join(work_dir, args["filename"])
        loaded = load_dicom_view(Path(args["dcm_path"]), cache_dir=cfg.cache_dir)
        crop = CropBox(*args["crop"]) if args.get("crop") else None
        params = RenderParams(
            crop=crop,
            window_center=args.get("wc"),
            window_width=args.get("ww"),
            pmin=args.get("pmin"),
            pmax=args.get("pmax"),
            preset=args.get("preset"),
            clahe_clip=float(args.get("clahe", 0.0)),
            gamma=float(args.get("gamma", 1.0)),
            invert=bool(args.get("invert", False)),
            colormap=args.get("colormap", "none"),
            zoom=float(args.get("zoom", 1.0)),
            grid=bool(args.get("grid", True)),
            grid_step=args.get("grid_step"),
        )
        res = render_dicom_view(loaded, out_path, params)
        images_to_attach.append((f"Render {out_path.name}", out_path, req_detail))
        return asdict(res), images_to_attach

    if name == "sweep_view":
        out_path = _safe_join(work_dir, args["filename"])
        loaded = load_dicom_view(Path(args["dcm_path"]), cache_dir=cfg.cache_dir)
        crop = CropBox(*args["crop"]) if args.get("crop") else None
        res = render_window_sweep(
            loaded,
            out_path,
            crop=crop,
            clahe_clip=float(args.get("clahe", 0.0)),
            zoom=float(args.get("zoom", 1.0)),
            grid=bool(args.get("grid", True)),
        )
        images_to_attach.append((f"Sweep {out_path.name}", out_path, req_detail))
        return asdict(res), images_to_attach

    if name == "measure_view":
        loaded = load_dicom_view(Path(args["dcm_path"]), cache_dir=cfg.cache_dir)
        out: dict[str, Any] = {"view_id": loaded.meta.view_id}
        preview_specs: list[AnnotationSpec] = []
        if args.get("p1") and args.get("p2"):
            pt1 = (float(args["p1"][0]), float(args["p1"][1]))
            pt2 = (float(args["p2"][0]), float(args["p2"][1]))
            out["distance"] = asdict(measure_distance(pt1, pt2, loaded.meta.spacing))
            preview_specs.append(AnnotationSpec(kind="caliper", points=[pt1, pt2], color="#00E5FF"))
            if args.get("den_p1") and args.get("den_p2"):
                d1 = (float(args["den_p1"][0]), float(args["den_p1"][1]))
                d2 = (float(args["den_p2"][0]), float(args["den_p2"][1]))
                out["ratio"] = asdict(
                    measure_ratio(pt1, pt2, d1, d2, loaded.meta.spacing, label=args.get("label", "ratio"))
                )
                preview_specs.append(AnnotationSpec(kind="caliper", points=[d1, d2], color="#FFD166"))
        if args.get("vhs_long") and args.get("vhs_short") and args.get("vhs_spine"):
            vl = args["vhs_long"]
            vs = args["vhs_short"]
            lp1, lp2 = (float(vl[0]), float(vl[1])), (float(vl[2]), float(vl[3]))
            sp1, sp2 = (float(vs[0]), float(vs[1])), (float(vs[2]), float(vs[3]))
            spine_pts = [(float(pt[0]), float(pt[1])) for pt in args["vhs_spine"]]
            vhs_res = compute_vhs(
                long_p1=lp1,
                long_p2=lp2,
                short_p1=sp1,
                short_p2=sp2,
                spine_points=spine_pts,
                spacing=loaded.meta.spacing,
                n_vertebrae=float(args.get("vhs_vertebrae", 1.0)),
            )
            out["vhs"] = asdict(vhs_res)
            preview_specs.append(
                AnnotationSpec(kind="caliper", points=[lp1, lp2], text=f"L {vhs_res.long_axis_v:.2f}v", color="#00E5FF")
            )
            preview_specs.append(
                AnnotationSpec(kind="caliper", points=[sp1, sp2], text=f"S {vhs_res.short_axis_v:.2f}v", color="#FFD166")
            )
            for idx, pt in enumerate(spine_pts):
                preview_specs.append(
                    AnnotationSpec(
                        kind="circle",
                        points=[pt],
                        radius=6.0,
                        text=f"T{4 + idx}" if idx in (0, len(spine_pts) - 1) else None,
                        color="#38BDF8",
                        thickness=2,
                    )
                )
        if args.get("preview_filename") and preview_specs:
            prev_path = _safe_join(work_dir, args["preview_filename"])
            crop = _auto_crop_for_annotations(preview_specs, loaded.meta.width, loaded.meta.height, pad_scale=1.8)
            render_annotated_figure(loaded, prev_path, RenderParams(crop=crop, preset="soft_tissue"), preview_specs)
            out["preview_png"] = str(prev_path)
            images_to_attach.append((f"Measure preview {prev_path.name}", prev_path, None))
        return out, images_to_attach

    if name == "cite_finding":
        out_path = _safe_join(figures_dir, args["filename"])
        loaded = load_dicom_view(Path(args["dcm_path"]), cache_dir=cfg.cache_dir)
        crop = CropBox(*args["crop"]) if args.get("crop") else None
        specs = _parse_annotation_specs(args["targets"])
        params = RenderParams(
            crop=crop,
            preset=args.get("preset", "soft_tissue"),
            clahe_clip=float(args.get("clahe", 0.0)),
            invert=bool(args.get("invert", False)),
            zoom=float(args.get("zoom", 1.5)),
            grid=False,
        )
        res = render_citation_figure(
            loaded,
            out_path,
            params,
            specs,
            pad_scale=float(args.get("pad", 3.5)),
            inset=bool(args.get("inset", True)),
            scale_bar_mm=args.get("scale_bar_mm"),
            cite_id=args.get("cite_id"),
        )
        images_to_attach.append((f"Citation figure figures/{out_path.name}", out_path, None))
        return asdict(res), images_to_attach

    if name == "annotate_view":
        out_path = _safe_join(figures_dir, args["filename"])
        if args.get("panels"):
            panels = [(Path(p["path"]), p["caption"]) for p in args["panels"]]
            render_side_by_side(panels, out_path)
            images_to_attach.append((f"Annotated panel figures/{out_path.name}", out_path, None))
            return {"output_path": str(out_path), "panels": len(panels)}, images_to_attach

        loaded = load_dicom_view(Path(args["dcm_path"]), cache_dir=cfg.cache_dir)
        crop = CropBox(*args["crop"]) if args.get("crop") else None
        specs = _parse_annotation_specs(args.get("annotations") or [])
        params = RenderParams(
            crop=crop,
            preset=args.get("preset"),
            clahe_clip=float(args.get("clahe", 0.0)),
            invert=bool(args.get("invert", False)),
            zoom=float(args.get("zoom", 1.0)),
            grid=False,
        )
        res = render_annotated_figure(
            loaded,
            out_path,
            params,
            specs,
            scale_bar_mm=args.get("scale_bar_mm"),
            title=args.get("title"),
        )
        images_to_attach.append((f"Annotated figure figures/{out_path.name}", out_path, None))
        return asdict(res), images_to_attach

    if name == "read_chart_file":
        target = Path(args["path"]).resolve()
        if allowed_charts and target not in allowed_charts:
            raise ValueError(f"Chart file not in discovered study charts: {args['path']}")
        if not target.is_file():
            raise FileNotFoundError(f"Chart file not found: {target}")
        if target.suffix.lower() in _IMAGE_SUFFIXES:
            images_to_attach.append((f"Chart image {target.name}", target, None))
            return {"path": str(target), "kind": "image", "attached": True}, images_to_attach
        return {"path": str(target), "kind": "text", "content": target.read_text(encoding="utf-8", errors="replace")}, []

    if name == "tile_view":
        tile_dir = _safe_join(work_dir, args["subdir"])
        loaded = load_dicom_view(Path(args["dcm_path"]), cache_dir=cfg.cache_dir)
        tiles = render_foreground_tiles(
            loaded,
            tile_dir,
            rows=int(args.get("rows", 2)),
            cols=int(args.get("cols", 2)),
            overlap=float(args.get("overlap", 0.15)),
            preset=args.get("preset", "soft_tissue"),
            invert=bool(args.get("invert", False)),
            grid=True,
        )
        for t in tiles:
            images_to_attach.append((f"Tile {t.output_path.name}", t.output_path, req_detail))
        return {"view_id": loaded.meta.view_id, "tiles": [asdict(t) for t in tiles]}, images_to_attach

    if name == "compare_rois":
        loaded = load_dicom_view(Path(args["dcm_path"]), cache_dir=cfg.cache_dir)
        b1, b2 = CropBox(*args["box1"]), CropBox(*args["box2"])
        l1, l2 = args.get("label1", "roi1"), args.get("label2", "roi2")
        cmp_res = compare_rois(loaded, b1, b2, label1=l1, label2=l2)
        out: dict[str, Any] = {"view_id": loaded.meta.view_id, "comparison": asdict(cmp_res)}
        if args.get("preview_filename"):
            prev_path = _safe_join(work_dir, args["preview_filename"])
            specs = [
                AnnotationSpec(
                    kind="box",
                    points=[(float(cmp_res.box1.x), float(cmp_res.box1.y)), (float(cmp_res.box1.x + cmp_res.box1.w), float(cmp_res.box1.y + cmp_res.box1.h))],
                    text=f"{l1} ({cmp_res.stats1['mean']:.0f})",
                    color="#00E5FF",
                ),
                AnnotationSpec(
                    kind="box",
                    points=[(float(cmp_res.box2.x), float(cmp_res.box2.y)), (float(cmp_res.box2.x + cmp_res.box2.w), float(cmp_res.box2.y + cmp_res.box2.h))],
                    text=f"{l2} ({cmp_res.stats2['mean']:.0f})",
                    color="#FF3366",
                ),
            ]
            crop = _auto_crop_for_annotations(specs, loaded.meta.width, loaded.meta.height, pad_scale=1.8)
            render_annotated_figure(loaded, prev_path, RenderParams(crop=crop, preset="mediastinum"), specs)
            out["preview_png"] = str(prev_path)
            images_to_attach.append((f"ROI comparison {prev_path.name}", prev_path, None))
        return out, images_to_attach

    if name == "write_and_compile_report":
        md_path = _safe_join(cfg.out_dir, "report.md")
        md_path.write_text(args["markdown"], encoding="utf-8")
        dcms, _ = discover_study(cfg.study_path, chart_path=cfg.chart_path)
        views_meta = [load_dicom_view(d, cache_dir=cfg.cache_dir).meta for d in dcms]
        html_path = build_html_report(md_path, views_meta=views_meta, title=args.get("title"))
        state["report_md"] = md_path
        state["report_html"] = html_path
        return {"markdown_path": str(md_path), "html_path": str(html_path)}, []

    raise ValueError(f"Unknown tool: {name}")


def _resolve_client(cfg: ReviewRunConfig, client: Any | None) -> Any:
    if client is not None:
        return client
    api_key = cfg.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing API key. Pass --api-key or set OPENAI_API_KEY.")
    base_url = cfg.base_url or os.environ.get("OPENAI_BASE_URL")
    return OpenAI(api_key=api_key, base_url=base_url)


def _add_usage(totals: dict[str, int], resp: Any) -> None:
    usage = getattr(resp, "usage", None)
    if usage is not None:
        totals["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
        totals["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
        totals["total_tokens"] += int(getattr(usage, "total_tokens", 0) or 0)


def _run_agent_loop(
    client: Any,
    cfg: ReviewRunConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    allowed_charts: set[Path],
    state: dict[str, Any],
    *,
    figures_root: Path | None = None,
    log_prefix: str = "",
) -> tuple[str, int, dict[str, int], list[tuple[str, Path, str | None]]]:
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    produced_citations: list[tuple[str, Path, str | None]] = []
    turns = 0

    while True:
        turns += 1
        req_kwargs: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "tools": tools,
        }
        if cfg.reasoning_effort:
            req_kwargs["reasoning_effort"] = cfg.reasoning_effort

        resp = client.chat.completions.create(**req_kwargs)
        _add_usage(usage_totals, resp)

        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ]
        messages.append(assistant_entry)

        if not tool_calls:
            print(
                f"[{log_prefix}turn {turns}] finished (total_tokens={usage_totals['total_tokens']})",
                file=sys.stderr,
            )
            return msg.content or "", turns, usage_totals, produced_citations

        pending_images: list[tuple[str, Path, str | None]] = []
        for tc in tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                print(f"[{log_prefix}turn {turns}] tool={fn_name}", file=sys.stderr)
                result_obj, imgs = _execute_tool(
                    fn_name,
                    fn_args,
                    cfg,
                    allowed_charts,
                    state,
                    figures_root=figures_root,
                )
                pending_images.extend(imgs)
                if fn_name in ("cite_finding", "annotate_view"):
                    produced_citations.extend(imgs)
            except Exception as exc:
                result_obj = {"error": f"{type(exc).__name__}: {exc}"}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result_obj, default=str),
                }
            )

        if pending_images:
            content_parts: list[dict[str, Any]] = [
                {"type": "text", "text": "Attached rendered image(s) from the tool call(s) above for visual inspection:"}
            ]
            for caption, img_path, detail_override in pending_images:
                content_parts.append({"type": "text", "text": f"Image: {caption}"})
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _encode_image_data_url(img_path), "detail": detail_override or cfg.image_detail},
                    }
                )
            messages.append({"role": "user", "content": content_parts})


def run_api_review(cfg: ReviewRunConfig, *, client: Any | None = None) -> ReviewRunResult:
    """Run an uncapped iterative X-ray review loop against OpenAI or any OpenAI-compatible API."""
    client = _resolve_client(cfg, client)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.session_dir.mkdir(parents=True, exist_ok=True)

    user_prompt = (
        f"Conduct a thorough, iterative 16-bit radiographic review of the DICOM study at `{cfg.study_path}`. "
        f"Start by calling `inspect_study`, then systematically examine all views with crops, multi-window sweeps, "
        f"calibrated measurements/VHS previews, and visually verified citation/annotated figures before calling "
        f"`write_and_compile_report`."
    )
    if cfg.prompt_extra:
        user_prompt += f"\n\nAdditional instructions: {cfg.prompt_extra}"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    allowed_charts: set[Path] = set()
    state: dict[str, Any] = {"report_md": None, "report_html": None}
    final_msg, turns, usage_totals, _ = _run_agent_loop(
        client, cfg, messages, _tool_schemas(), allowed_charts, state
    )
    return ReviewRunResult(
        report_md=state["report_md"],
        report_html=state["report_html"],
        final_message=final_msg,
        turns=turns,
        usage=usage_totals,
    )


def _extract_inconsistencies(
    client: Any,
    cfg: ReviewRunConfig,
    summary_a: str,
    summary_b: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    prompt = (
        "Compare these two independent blind radiographic reads and list ONLY meaningful inconsistencies "
        "(findings noted by one read and not the other, or regions interpreted differently). "
        "Keep every item strictly neutral—do NOT reveal which reader said what or their confidence level. "
        "Return ONLY a JSON array of objects with keys `region`, `coords`, and `question` (or `[]` if none).\n\n"
        f"--- Read 1 ---\n{summary_a}\n\n--- Read 2 ---\n{summary_b}"
    )
    req_kwargs: dict[str, Any] = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": "You neutrally extract divergent regions between two independent reads as JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    if cfg.reasoning_effort:
        req_kwargs["reasoning_effort"] = cfg.reasoning_effort

    resp = client.chat.completions.create(**req_kwargs)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    _add_usage(usage, resp)
    raw = (resp.choices[0].message.content or "[]").strip()
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return [], usage
    try:
        parsed = json.loads(match.group(0))
        return (parsed if isinstance(parsed, list) else []), usage
    except json.JSONDecodeError:
        return [], usage


def run_dual_read_review(cfg: ReviewRunConfig, *, client: Any | None = None) -> ReviewRunResult:
    """Run two blind parallel readers, a 1-round neutral inconsistency follow-up, and final citation synthesis."""
    client = _resolve_client(cfg, client)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.session_dir.mkdir(parents=True, exist_ok=True)

    reader_tools = [t for t in _tool_schemas() if t["function"]["name"] != "write_and_compile_report"]
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    total_turns = 0

    def _merge_usage(u: dict[str, int]) -> None:
        for k in total_usage:
            total_usage[k] += u.get(k, 0)

    def _start_reader(label: str, lens_hint: str) -> dict[str, Any]:
        sub_dir = cfg.session_dir / label
        sub_cfg = replace(cfg, session_dir=sub_dir)
        sub_cfg.session_dir.mkdir(parents=True, exist_ok=True)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Perform an independent blind 16-bit radiographic read of `{cfg.study_path}`. "
                    f"{lens_hint} Report your observations with exact source `(x, y)` coordinates, measurements, "
                    f"and open uncertainties. Do not compile a final HTML report."
                ),
            },
        ]
        charts: set[Path] = set()
        st: dict[str, Any] = {}
        summary, turns, usage, _ = _run_agent_loop(
            client,
            sub_cfg,
            msgs,
            reader_tools,
            charts,
            st,
            figures_root=sub_dir / "citations",
            log_prefix=f"{label}:",
        )
        return {
            "label": label,
            "cfg": sub_cfg,
            "messages": msgs,
            "charts": charts,
            "state": st,
            "stage1": summary,
            "stage2": "",
            "citations": [],
            "turns": turns,
            "usage": usage,
        }

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(
            _start_reader,
            "reader_a",
            "Start with `inspect_study` and explore across standard survey, lung, bone, and multi-window sweeps.",
        )
        fut_b = pool.submit(
            _start_reader,
            "reader_b",
            "Start with `inspect_study` and lean into overlapping foreground `tile_view`, `mediastinum`, `soft_tissue`, and inverted passes.",
        )
        ra = fut_a.result()
        rb = fut_b.result()

    total_turns += ra["turns"] + rb["turns"]
    _merge_usage(ra["usage"])
    _merge_usage(rb["usage"])

    inconsistencies, ext_usage = _extract_inconsistencies(client, cfg, ra["stage1"], rb["stage1"])
    total_turns += 1
    _merge_usage(ext_usage)

    if inconsistencies:
        inc_json = json.dumps(inconsistencies, indent=2)
        followup_prompt = (
            "The following regions had inconsistencies across independent reads (framed neutrally):\n"
            f"```json\n{inc_json}\n```\n"
            "For each region, re-examine the 16-bit data, generate a visual reference via `cite_finding` "
            "(and `compare_rois` if helpful), and explain both the visual cues that support your current "
            "hypothesis and the cues that support alternative interpretations. Treat visual cues as supporting "
            "evidence for judgment calls rather than absolute proof, and state whether you revise or stand by your read."
        )

        def _run_followup(r: dict[str, Any]) -> None:
            r["messages"].append({"role": "user", "content": followup_prompt})
            s2, t2, u2, cits = _run_agent_loop(
                client,
                r["cfg"],
                r["messages"],
                reader_tools,
                r["charts"],
                r["state"],
                figures_root=r["cfg"].session_dir / "citations",
                log_prefix=f"{r['label']}:followup:",
            )
            r["stage2"] = s2
            r["citations"] = cits
            r["turns2"] = t2
            r["usage2"] = u2

        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(_run_followup, ra)
            fb = pool.submit(_run_followup, rb)
            fa.result()
            fb.result()

        total_turns += ra.get("turns2", 0) + rb.get("turns2", 0)
        _merge_usage(ra.get("usage2", {}))
        _merge_usage(rb.get("usage2", {}))

    # Stage 3: Main Agent reviews both readers' notes + Stage 2 visual citations and synthesizes the final report
    synth_system = (
        _SYSTEM_PROMPT
        + "\nRole: Final Synthesizer. You are reviewing two independent blind reads plus their neutral "
        "inconsistency follow-ups and visual citations. Treat agreement as a converging data point and "
        "remaining splits as open judgment calls/competing hypotheses supported by visual cues (never absolute proof). "
        "Inspect the attached citations (and pull any additional views if helpful), create clean final figures in "
        "`figures/`, and compile `report.md` and `report.html` via `write_and_compile_report`."
    )
    synth_text = (
        f"Synthesize the final radiographic report for `{cfg.study_path}` from the two independent reads below.\n\n"
        f"## Reader A — Blind Read\n{ra['stage1']}\n\n"
        f"## Reader B — Blind Read\n{rb['stage1']}\n\n"
    )
    if inconsistencies:
        synth_text += (
            f"## Neutral Inconsistencies Checked\n```json\n{json.dumps(inconsistencies, indent=2)}\n```\n\n"
            f"## Reader A — Inconsistency Follow-Up\n{ra['stage2']}\n\n"
            f"## Reader B — Inconsistency Follow-Up\n{rb['stage2']}\n"
        )
    if cfg.prompt_extra:
        synth_text += f"\nAdditional instructions: {cfg.prompt_extra}\n"

    synth_user_parts: list[dict[str, Any]] = [{"type": "text", "text": synth_text}]
    for r in (ra, rb):
        for caption, img_path, _ in r["citations"]:
            if img_path.is_file():
                synth_user_parts.append({"type": "text", "text": f"{r['label']} citation: {caption}"})
                synth_user_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _encode_image_data_url(img_path), "detail": cfg.image_detail},
                    }
                )

    synth_messages: list[dict[str, Any]] = [
        {"role": "system", "content": synth_system},
        {"role": "user", "content": synth_user_parts},
    ]
    synth_charts = ra["charts"] | rb["charts"]
    synth_state: dict[str, Any] = {"report_md": None, "report_html": None}
    final_msg, m_turns, m_usage, _ = _run_agent_loop(
        client,
        cfg,
        synth_messages,
        _tool_schemas(),
        synth_charts,
        synth_state,
        log_prefix="synthesizer:",
    )
    total_turns += m_turns
    _merge_usage(m_usage)

    return ReviewRunResult(
        report_md=synth_state["report_md"],
        report_html=synth_state["report_html"],
        final_message=final_msg,
        turns=total_turns,
        usage=total_usage,
    )
