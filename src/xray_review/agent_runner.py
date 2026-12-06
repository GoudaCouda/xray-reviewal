from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import sys
from dataclasses import asdict, dataclass, field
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

_SYSTEM_PROMPT = """You are an iterative veterinary radiology review assistant operating on 16-bit DICOM radiographs.
You have tools to inspect the study, render custom 16-bit crops (with coordinate grids), generate 2x2 multi-window sweeps, take calibrated measurements and Buchanan VHS scores (with visual previews), create auto-framed visual citation figures (`cite_finding`) and annotated figures (`annotate_view`), read optional clinical chart files, and compile the final Markdown + HTML report.

Guidelines:
- All `(x, y)` coordinates across crops, measurements, citations, and annotations use full-resolution source DICOM pixel coordinates read directly from gridded renders.
- Source `.dcm` files are strictly read-only.
- Every generated PNG is automatically shown back to you as an image after the tool call; inspect your crops, sweeps, measurement previews, and final figures visually before writing the report.
- Do not declare obscured lung zones (behind the diaphragm/liver, retrocardiac, cranial mediastinum/heart base, or breast/forelimb shadows) clear on a lung window alone—check them with `sweep_view`, `mediastinum`, or `soft_tissue` windows.
- Guard against satisfaction of search: do not stop searching after spotting small crisp calcifications or end-on vessels, and when a localized opacity coincides with a secondary structural sign (such as tracheal deviation, asymmetric 16-bit density via `compare_rois`, or silhouette rounding), keep mass/lesion in the differential rather than dismissing it outright as artifact or fat.
- When `spacing.source == "ImagerPixelSpacing"`, note that millimeter values are detector-plane estimates subject to magnification and pair them with magnification-invariant ratios where helpful.
- When ready, write `report.md` referencing your figures as `figures/<filename>` and compile `report.html` via `write_and_compile_report`.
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
                    "properties": {"render_survey": {"type": "boolean", "default": True}},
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
) -> tuple[dict[str, Any], list[tuple[str, Path]]]:
    work_dir = cfg.session_dir / "work"
    survey_dir = cfg.session_dir / "survey"
    figures_dir = cfg.out_dir / "figures"
    images_to_attach: list[tuple[str, Path]] = []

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
                    "study_date": meta.study_date,
                }
            survey_png: str | None = None
            if render_survey:
                clean_id = re.sub(r"^\d+_", "", meta.view_id)
                png_path = _safe_join(survey_dir, f"{idx:02d}_{clean_id}.png")
                render_dicom_view(loaded, png_path, RenderParams(preset="survey", grid=True))
                survey_png = str(png_path)
                images_to_attach.append((f"Survey {meta.view_name} ({png_path.name})", png_path))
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
        images_to_attach.append((f"Render {out_path.name}", out_path))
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
        images_to_attach.append((f"Sweep {out_path.name}", out_path))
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
            images_to_attach.append((f"Measure preview {prev_path.name}", prev_path))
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
        images_to_attach.append((f"Citation figure figures/{out_path.name}", out_path))
        return asdict(res), images_to_attach

    if name == "annotate_view":
        out_path = _safe_join(figures_dir, args["filename"])
        if args.get("panels"):
            panels = [(Path(p["path"]), p["caption"]) for p in args["panels"]]
            render_side_by_side(panels, out_path)
            images_to_attach.append((f"Annotated panel figures/{out_path.name}", out_path))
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
        images_to_attach.append((f"Annotated figure figures/{out_path.name}", out_path))
        return asdict(res), images_to_attach

    if name == "read_chart_file":
        target = Path(args["path"]).resolve()
        if allowed_charts and target not in allowed_charts:
            raise ValueError(f"Chart file not in discovered study charts: {args['path']}")
        if not target.is_file():
            raise FileNotFoundError(f"Chart file not found: {target}")
        if target.suffix.lower() in _IMAGE_SUFFIXES:
            images_to_attach.append((f"Chart image {target.name}", target))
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
            images_to_attach.append((f"Tile {t.output_path.name}", t.output_path))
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
            images_to_attach.append((f"ROI comparison {prev_path.name}", prev_path))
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


def run_api_review(cfg: ReviewRunConfig, *, client: Any | None = None) -> ReviewRunResult:
    """Run an uncapped iterative X-ray review loop against OpenAI or any OpenAI-compatible API."""
    if client is None:
        api_key = cfg.api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing API key. Pass --api-key or set OPENAI_API_KEY.")
        base_url = cfg.base_url or os.environ.get("OPENAI_BASE_URL")
        client = OpenAI(api_key=api_key, base_url=base_url)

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
    tools = _tool_schemas()
    allowed_charts: set[Path] = set()
    state: dict[str, Any] = {"report_md": None, "report_html": None}
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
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
        if getattr(resp, "usage", None) is not None:
            usage_totals["prompt_tokens"] += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
            usage_totals["completion_tokens"] += int(getattr(resp.usage, "completion_tokens", 0) or 0)
            usage_totals["total_tokens"] += int(getattr(resp.usage, "total_tokens", 0) or 0)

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
                f"[turn {turns}] finished (total_tokens={usage_totals['total_tokens']})",
                file=sys.stderr,
            )
            return ReviewRunResult(
                report_md=state["report_md"],
                report_html=state["report_html"],
                final_message=msg.content or "",
                turns=turns,
                usage=usage_totals,
            )

        pending_images: list[tuple[str, Path]] = []
        for tc in tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                print(f"[turn {turns}] tool={fn_name}", file=sys.stderr)
                result_obj, imgs = _execute_tool(fn_name, fn_args, cfg, allowed_charts, state)
                pending_images.extend(imgs)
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
            for caption, img_path in pending_images:
                content_parts.append({"type": "text", "text": f"Image: {caption}"})
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _encode_image_data_url(img_path), "detail": cfg.image_detail},
                    }
                )
            messages.append({"role": "user", "content": content_parts})
