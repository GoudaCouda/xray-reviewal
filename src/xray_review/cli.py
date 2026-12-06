from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, Optional

import typer
from PIL import ImageColor

from xray_review.agent_runner import ReviewRunConfig, run_api_review, run_dual_read_review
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

app = typer.Typer(
    name="xray",
    help="Iterative 16-bit DICOM veterinary radiology review CLI.",
    no_args_is_help=True,
)


def _json_out(payload: dict[str, Any]) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


def _parse_crop(crop_str: str | None) -> CropBox | None:
    if not crop_str:
        return None
    parts = [int(float(p.strip())) for p in crop_str.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter("--crop must be x,y,w,h")
    return CropBox(*parts)


def _parse_point(pt_str: str) -> tuple[float, float]:
    parts = [float(p.strip()) for p in pt_str.split(",")]
    if len(parts) != 2:
        raise typer.BadParameter(f"Point must be x,y (got {pt_str!r})")
    return (parts[0], parts[1])


def _parse_segment(seg_str: str) -> tuple[tuple[float, float], tuple[float, float]]:
    parts = [float(p.strip()) for p in seg_str.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter(f"Segment must be x1,y1,x2,y2 (got {seg_str!r})")
    return (parts[0], parts[1]), (parts[2], parts[3])


def _split_coords_label_color(raw: str, expected_nums: int, default_color: str = "#00E5FF") -> tuple[list[float], str | None, str]:
    if ":" in raw:
        coords_part, rest = raw.split(":", 1)
    else:
        coords_part, rest = raw, ""

    nums = [float(x.strip()) for x in coords_part.split(",")]
    if len(nums) != expected_nums:
        raise typer.BadParameter(f"Expected {expected_nums} comma-separated numbers in {raw!r}")

    label: str | None = None
    color = default_color
    if rest:
        if ":" in rest:
            maybe_label, maybe_color = rest.rsplit(":", 1)
            try:
                ImageColor.getrgb(maybe_color.strip())
                label = maybe_label.strip() or None
                color = maybe_color.strip()
            except ValueError:
                label = rest.strip() or None
        else:
            try:
                ImageColor.getrgb(rest.strip())
                color = rest.strip()
            except ValueError:
                label = rest.strip() or None
    return nums, label, color


@app.command("inspect")
def inspect_cmd(
    target: Path = typer.Argument(..., help="Study directory or single .dcm file."),
    out_dir: Path = typer.Option(Path("sessions/inspect"), "--out-dir", help="Directory for gridded survey PNGs."),
    chart: Optional[Path] = typer.Option(None, "--chart", help="Optional clinical chart file or directory."),
    survey: bool = typer.Option(True, "--survey/--no-survey", help="Render full-study gridded survey PNGs."),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Inspect DICOM metadata, spacing, percentiles, chart paths, and render survey PNGs."""
    dcms, charts = discover_study(target, chart_path=chart)
    if not dcms:
        typer.echo(f"No .dcm files found under {target}", err=True)
        raise typer.Exit(code=1)

    views_out: list[dict[str, Any]] = []
    patient_summary: dict[str, Any] = {}
    survey_dir = out_dir / "survey"

    for idx, dcm_path in enumerate(dcms, start=1):
        loaded = load_dicom_view(dcm_path, cache_dir=cache_dir)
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
        if survey:
            clean_id = re.sub(r"^\d+_", "", meta.view_id)
            png_path = survey_dir / f"{idx:02d}_{clean_id}.png"
            render_dicom_view(loaded, png_path, RenderParams(preset="survey", grid=True))
            survey_png = str(png_path)

        views_out.append(
            {
                "view_id": meta.view_id,
                "view_name": meta.view_name,
                "dcm_path": str(meta.dcm_path),
                "width": meta.width,
                "height": meta.height,
                "bits_stored": meta.bits_stored,
                "photometric": meta.photometric,
                "kvp": meta.kvp,
                "spacing": asdict(meta.spacing),
                "intensity_percentiles": meta.intensity_percentiles,
                "survey_png": survey_png,
            }
        )

    _json_out(
        {
            "patient": patient_summary,
            "views": views_out,
            "discovered_charts": [str(p) for p in charts],
        }
    )


@app.command("render")
def render_cmd(
    dcm_path: Path = typer.Argument(..., help="Path to source .dcm file."),
    out: Path = typer.Option(..., "--out", help="Output lossless PNG path."),
    crop: Optional[str] = typer.Option(None, "--crop", help="Source crop x,y,w,h."),
    wc: Optional[float] = typer.Option(None, "--wc", help="Explicit window center."),
    ww: Optional[float] = typer.Option(None, "--ww", help="Explicit window width."),
    pmin: Optional[float] = typer.Option(None, "--pmin", help="ROI lower percentile."),
    pmax: Optional[float] = typer.Option(None, "--pmax", help="ROI upper percentile."),
    preset: Optional[Literal["survey", "bone", "lung", "soft_tissue", "abdomen", "mediastinum"]] = typer.Option(
        None, "--preset", help="Windowing preset."
    ),
    clahe: float = typer.Option(0.0, "--clahe", help="16-bit CLAHE clip limit (0 disables)."),
    gamma: float = typer.Option(1.0, "--gamma", help="Gamma correction."),
    invert: bool = typer.Option(False, "--invert", help="Invert grayscale (bone-black)."),
    colormap: Literal["none", "bone", "inferno", "viridis", "turbo"] = typer.Option(
        "none", "--colormap", help="Optional false-color map."
    ),
    zoom: float = typer.Option(1.0, "--zoom", help="Zoom scale factor."),
    max_dim: Optional[int] = typer.Option(2200, "--max-dim", help="Max output dimension."),
    grid: bool = typer.Option(True, "--grid/--no-grid", help="Overlay source-pixel coordinate grid."),
    grid_step: Optional[int] = typer.Option(None, "--grid-step", help="Grid spacing in source pixels."),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Render a 16-bit DICOM view or crop to a lossless 8-bit PNG."""
    loaded = load_dicom_view(dcm_path, cache_dir=cache_dir)
    params = RenderParams(
        crop=_parse_crop(crop),
        window_center=wc,
        window_width=ww,
        pmin=pmin,
        pmax=pmax,
        preset=preset,
        clahe_clip=clahe,
        gamma=gamma,
        invert=invert,
        colormap=colormap,
        zoom=zoom,
        max_dim=max_dim,
        grid=grid,
        grid_step=grid_step,
    )
    res = render_dicom_view(loaded, out, params)
    _json_out(asdict(res))


@app.command("sweep")
def sweep_cmd(
    dcm_path: Path = typer.Argument(..., help="Path to source .dcm file."),
    out: Path = typer.Option(..., "--out", help="Output 2x2 contact-sheet PNG path."),
    crop: Optional[str] = typer.Option(None, "--crop", help="Source crop x,y,w,h."),
    clahe: float = typer.Option(0.0, "--clahe", help="Optional 16-bit CLAHE clip limit."),
    zoom: float = typer.Option(1.0, "--zoom", help="Zoom scale factor per tile."),
    max_dim: Optional[int] = typer.Option(1100, "--max-dim", help="Max dimension per tile."),
    grid: bool = typer.Option(True, "--grid/--no-grid", help="Overlay source-pixel coordinate grid on tiles."),
    grid_step: Optional[int] = typer.Option(None, "--grid-step", help="Grid spacing in source pixels."),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Render a 2x2 multi-window contact sheet (soft_tissue, lung, bone, inverted) from 16-bit source."""
    loaded = load_dicom_view(dcm_path, cache_dir=cache_dir)
    res = render_window_sweep(
        loaded,
        out,
        crop=_parse_crop(crop),
        clahe_clip=clahe,
        zoom=zoom,
        max_dim=max_dim,
        grid=grid,
        grid_step=grid_step,
    )
    _json_out(asdict(res))


@app.command("tile")
def tile_cmd(
    dcm_path: Path = typer.Argument(..., help="Path to source .dcm file."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Directory for overlapping foreground tiles."),
    rows: int = typer.Option(2, "--rows", help="Number of tile rows."),
    cols: int = typer.Option(2, "--cols", help="Number of tile columns."),
    overlap: float = typer.Option(0.15, "--overlap", help="Overlap fraction between adjacent tiles."),
    preset: Literal["survey", "bone", "lung", "soft_tissue", "abdomen", "mediastinum"] = typer.Option(
        "soft_tissue", "--preset", help="Windowing preset."
    ),
    clahe: float = typer.Option(0.0, "--clahe", help="Optional 16-bit CLAHE clip limit."),
    invert: bool = typer.Option(False, "--invert", help="Invert grayscale (bone-black)."),
    grid: bool = typer.Option(True, "--grid/--no-grid", help="Overlay source-pixel coordinate grid."),
    max_dim: Optional[int] = typer.Option(1400, "--max-dim", help="Max output dimension per tile."),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Trim dark air margins and slice foreground anatomy into overlapping gridded tiles."""
    loaded = load_dicom_view(dcm_path, cache_dir=cache_dir)
    tiles = render_foreground_tiles(
        loaded,
        out_dir,
        rows=rows,
        cols=cols,
        overlap=overlap,
        preset=preset,
        clahe_clip=clahe,
        invert=invert,
        grid=grid,
        max_dim=max_dim,
    )
    _json_out({"view_id": loaded.meta.view_id, "tiles": [asdict(t) for t in tiles]})


@app.command("compare-roi")
def compare_roi_cmd(
    dcm_path: Path = typer.Argument(..., help="Path to source .dcm file."),
    box1: str = typer.Option(..., "--box1", help="First ROI box x,y,w,h."),
    box2: str = typer.Option(..., "--box2", help="Second ROI box x,y,w,h."),
    label1: str = typer.Option("roi1", "--label1", help="Label for first ROI."),
    label2: str = typer.Option("roi2", "--label2", help="Label for second ROI."),
    preview: Optional[Path] = typer.Option(None, "--preview", help="Optional preview PNG plotting both ROI boxes."),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Compare raw 16-bit pixel density statistics between two symmetric ROIs."""
    loaded = load_dicom_view(dcm_path, cache_dir=cache_dir)
    b1 = _parse_crop(box1)
    b2 = _parse_crop(box2)
    assert b1 is not None and b2 is not None
    cmp_res = compare_rois(loaded, b1, b2, label1=label1, label2=label2)
    out: dict[str, Any] = {"view_id": loaded.meta.view_id, "comparison": asdict(cmp_res)}

    if preview is not None:
        specs = [
            AnnotationSpec(
                kind="box",
                points=[(float(cmp_res.box1.x), float(cmp_res.box1.y)), (float(cmp_res.box1.x + cmp_res.box1.w), float(cmp_res.box1.y + cmp_res.box1.h))],
                text=f"{label1} ({cmp_res.stats1['mean']:.0f})",
                color="#00E5FF",
            ),
            AnnotationSpec(
                kind="box",
                points=[(float(cmp_res.box2.x), float(cmp_res.box2.y)), (float(cmp_res.box2.x + cmp_res.box2.w), float(cmp_res.box2.y + cmp_res.box2.h))],
                text=f"{label2} ({cmp_res.stats2['mean']:.0f})",
                color="#FF3366",
            ),
        ]
        crop = _auto_crop_for_annotations(specs, loaded.meta.width, loaded.meta.height, pad_scale=1.8)
        render_annotated_figure(loaded, preview, RenderParams(crop=crop, preset="mediastinum"), specs)
        out["preview_png"] = str(preview)

    _json_out(out)


@app.command("measure")
def measure_cmd(
    dcm_path: Path = typer.Argument(..., help="Path to source .dcm file."),
    p1: Optional[str] = typer.Option(None, "--p1", help="Start point x,y."),
    p2: Optional[str] = typer.Option(None, "--p2", help="End point x,y."),
    den_p1: Optional[str] = typer.Option(None, "--den-p1", help="Denominator start x,y."),
    den_p2: Optional[str] = typer.Option(None, "--den-p2", help="Denominator end x,y."),
    label: str = typer.Option("ratio", "--label", help="Ratio label."),
    vhs_long: Optional[str] = typer.Option(None, "--vhs-long", help="Cardiac long axis x1,y1,x2,y2."),
    vhs_short: Optional[str] = typer.Option(None, "--vhs-short", help="Cardiac short axis x1,y1,x2,y2."),
    vhs_spine: Optional[str] = typer.Option(None, "--vhs-spine", help="T4+ vertebral landmarks x1,y1;x2,y2;..."),
    vhs_vertebrae: float = typer.Option(1.0, "--vhs-vertebrae", help="Vertebra count when 2 spine points given."),
    preview: Optional[Path] = typer.Option(None, "--preview", help="Optional verification PNG plotting measured calipers/landmarks."),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Compute calibrated distance, anatomical ratio, and/or Buchanan VHS."""
    loaded = load_dicom_view(dcm_path, cache_dir=cache_dir)
    out: dict[str, Any] = {"view_id": loaded.meta.view_id}
    preview_specs: list[AnnotationSpec] = []

    if (p1 is None) != (p2 is None):
        raise typer.BadParameter("Both --p1 and --p2 must be provided together.")
    if (den_p1 is None) != (den_p2 is None):
        raise typer.BadParameter("Both --den-p1 and --den-p2 must be provided together.")
    if (den_p1 or den_p2) and not (p1 and p2):
        raise typer.BadParameter("--den-p1/--den-p2 require --p1 and --p2.")

    vhs_flags = (vhs_long, vhs_short, vhs_spine)
    if any(vhs_flags) and not all(vhs_flags):
        raise typer.BadParameter("--vhs-long, --vhs-short, and --vhs-spine must all be provided together.")

    if p1 and p2:
        pt1 = _parse_point(p1)
        pt2 = _parse_point(p2)
        out["distance"] = asdict(measure_distance(pt1, pt2, loaded.meta.spacing))
        preview_specs.append(AnnotationSpec(kind="caliper", points=[pt1, pt2], color="#00E5FF"))
        if den_p1 and den_p2:
            dpt1, dpt2 = _parse_point(den_p1), _parse_point(den_p2)
            out["ratio"] = asdict(
                measure_ratio(pt1, pt2, dpt1, dpt2, loaded.meta.spacing, label=label)
            )
            preview_specs.append(AnnotationSpec(kind="caliper", points=[dpt1, dpt2], color="#FFD166"))

    if vhs_long and vhs_short and vhs_spine:
        lp1, lp2 = _parse_segment(vhs_long)
        sp1, sp2 = _parse_segment(vhs_short)
        spine_pts = [_parse_point(item) for item in vhs_spine.split(";") if item.strip()]
        vhs_res = compute_vhs(
            long_p1=lp1,
            long_p2=lp2,
            short_p1=sp1,
            short_p2=sp2,
            spine_points=spine_pts,
            spacing=loaded.meta.spacing,
            n_vertebrae=vhs_vertebrae,
        )
        out["vhs"] = asdict(vhs_res)
        preview_specs.append(AnnotationSpec(kind="caliper", points=[lp1, lp2], text=f"L {vhs_res.long_axis_v:.2f}v", color="#00E5FF"))
        preview_specs.append(AnnotationSpec(kind="caliper", points=[sp1, sp2], text=f"S {vhs_res.short_axis_v:.2f}v", color="#FFD166"))
        for idx, pt in enumerate(spine_pts):
            preview_specs.append(AnnotationSpec(kind="circle", points=[pt], radius=6.0, text=f"T{4 + idx}" if idx in (0, len(spine_pts) - 1) else None, color="#38BDF8", thickness=2))

    if len(out) == 1:
        typer.echo("Provide --p1/--p2 and/or --vhs-long/--vhs-short/--vhs-spine.", err=True)
        raise typer.Exit(code=2)

    if preview is not None and preview_specs:
        crop = _auto_crop_for_annotations(preview_specs, loaded.meta.width, loaded.meta.height, pad_scale=1.8)
        render_annotated_figure(loaded, preview, RenderParams(crop=crop, preset="soft_tissue"), preview_specs)
        out["preview_png"] = str(preview)

    _json_out(out)


@app.command("annotate")
def annotate_cmd(
    dcm_path: Optional[Path] = typer.Argument(None, help="Source .dcm file (optional with --side-by-side)."),
    out: Path = typer.Option(..., "--out", help="Output clean publication PNG path."),
    crop: Optional[str] = typer.Option(None, "--crop", help="Source crop x,y,w,h."),
    wc: Optional[float] = typer.Option(None, "--wc", help="Explicit window center."),
    ww: Optional[float] = typer.Option(None, "--ww", help="Explicit window width."),
    pmin: Optional[float] = typer.Option(None, "--pmin", help="ROI lower percentile."),
    pmax: Optional[float] = typer.Option(None, "--pmax", help="ROI upper percentile."),
    preset: Optional[Literal["survey", "bone", "lung", "soft_tissue", "abdomen", "mediastinum"]] = typer.Option(
        None, "--preset", help="Windowing preset."
    ),
    clahe: float = typer.Option(0.0, "--clahe", help="16-bit CLAHE clip limit."),
    gamma: float = typer.Option(1.0, "--gamma", help="Gamma correction."),
    invert: bool = typer.Option(False, "--invert", help="Invert grayscale."),
    colormap: Literal["none", "bone", "inferno", "viridis", "turbo"] = typer.Option("none", "--colormap"),
    zoom: float = typer.Option(1.0, "--zoom", help="Zoom scale factor."),
    max_dim: Optional[int] = typer.Option(2200, "--max-dim", help="Max output dimension."),
    circle: list[str] = typer.Option([], "--circle", help="cx,cy,r[:label[:color]]"),
    ellipse: list[str] = typer.Option([], "--ellipse", help="cx,cy,rx,ry[:label[:color]]"),
    box: list[str] = typer.Option([], "--box", help="x1,y1,x2,y2[:label[:color]]"),
    arrow: list[str] = typer.Option([], "--arrow", help="tail_x,tail_y,tip_x,tip_y[:label[:color]]"),
    caliper: list[str] = typer.Option([], "--caliper", help="x1,y1,x2,y2[:label[:color]]"),
    label: list[str] = typer.Option([], "--label", help="x,y,text[:color]"),
    spec_json: Optional[str] = typer.Option(None, "--spec-json", help="JSON list or path to JSON of AnnotationSpecs."),
    scale_bar_mm: Optional[float] = typer.Option(None, "--scale-bar-mm", help="Draw mm scale bar."),
    title: Optional[str] = typer.Option(None, "--title", help="Optional corner figure title."),
    side_by_side: Optional[str] = typer.Option(
        None, "--side-by-side", help="Comma-separated panel1.png::Caption1,panel2.png::Caption2"
    ),
    panel: list[str] = typer.Option(
        [], "--panel", help="Repeatable comma-safe side-by-side panel: path.png::Caption"
    ),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Render a clean, visually verifiable annotated reference figure or side-by-side panel."""
    if panel or side_by_side:
        panels: list[tuple[Path, str]] = []
        raw_entries = list(panel) if panel else side_by_side.split(",")  # type: ignore[union-attr]
        for entry in raw_entries:
            if "::" in entry:
                p_str, cap = entry.split("::", 1)
            else:
                p_str, cap = entry, ""
            panels.append((Path(p_str.strip()), cap.strip()))
        out_path = render_side_by_side(panels, out)
        _json_out({"output_path": str(out_path), "panels": len(panels)})
        return

    if dcm_path is None:
        typer.echo("Provide dcm_path unless --side-by-side is specified.", err=True)
        raise typer.Exit(code=2)

    specs: list[AnnotationSpec] = []
    for item in circle:
        nums, text, color = _split_coords_label_color(item, 3)
        specs.append(AnnotationSpec(kind="circle", points=[(nums[0], nums[1])], radius=nums[2], text=text, color=color))
    for item in ellipse:
        nums, text, color = _split_coords_label_color(item, 4)
        specs.append(AnnotationSpec(kind="ellipse", points=[(nums[0], nums[1])], rx=nums[2], ry=nums[3], text=text, color=color))
    for item in box:
        nums, text, color = _split_coords_label_color(item, 4)
        specs.append(AnnotationSpec(kind="box", points=[(nums[0], nums[1]), (nums[2], nums[3])], text=text, color=color))
    for item in arrow:
        nums, text, color = _split_coords_label_color(item, 4)
        specs.append(AnnotationSpec(kind="arrow", points=[(nums[0], nums[1]), (nums[2], nums[3])], text=text, color=color))
    for item in caliper:
        nums, text, color = _split_coords_label_color(item, 4)
        specs.append(AnnotationSpec(kind="caliper", points=[(nums[0], nums[1]), (nums[2], nums[3])], text=text, color=color))
    for item in label:
        parts = item.split(",", 2)
        if len(parts) < 3:
            raise typer.BadParameter(f"--label must be x,y,text[:color] (got {item!r})")
        lx, ly = float(parts[0].strip()), float(parts[1].strip())
        rest = parts[2]
        text_val, color = rest, "#00E5FF"
        if ":" in rest:
            maybe_t, maybe_c = rest.rsplit(":", 1)
            try:
                ImageColor.getrgb(maybe_c.strip())
                text_val, color = maybe_t, maybe_c.strip()
            except ValueError:
                pass
        specs.append(AnnotationSpec(kind="label", points=[(lx, ly)], text=text_val.strip(), color=color))

    if spec_json:
        raw_json = Path(spec_json).read_text(encoding="utf-8") if Path(spec_json).is_file() else spec_json
        for obj in json.loads(raw_json):
            specs.append(
                AnnotationSpec(
                    kind=obj["kind"],
                    points=[tuple(pt) for pt in obj["points"]],
                    radius=obj.get("radius"),
                    rx=obj.get("rx"),
                    ry=obj.get("ry"),
                    text=obj.get("text"),
                    color=obj.get("color", "#00E5FF"),
                    thickness=int(obj.get("thickness", 3)),
                )
            )

    loaded = load_dicom_view(dcm_path, cache_dir=cache_dir)
    params = RenderParams(
        crop=_parse_crop(crop),
        window_center=wc,
        window_width=ww,
        pmin=pmin,
        pmax=pmax,
        preset=preset,
        clahe_clip=clahe,
        gamma=gamma,
        invert=invert,
        colormap=colormap,
        zoom=zoom,
        max_dim=max_dim,
        grid=False,
    )
    res = render_annotated_figure(
        loaded,
        out,
        params,
        specs,
        scale_bar_mm=scale_bar_mm,
        title=title,
    )
    _json_out(asdict(res))


@app.command("cite")
def cite_cmd(
    dcm_path: Path = typer.Argument(..., help="Path to source .dcm file."),
    out: Path = typer.Option(..., "--out", help="Output citation PNG path."),
    crop: Optional[str] = typer.Option(None, "--crop", help="Optional manual source crop x,y,w,h (auto-framed if omitted)."),
    wc: Optional[float] = typer.Option(None, "--wc", help="Explicit window center."),
    ww: Optional[float] = typer.Option(None, "--ww", help="Explicit window width."),
    pmin: Optional[float] = typer.Option(None, "--pmin", help="ROI lower percentile."),
    pmax: Optional[float] = typer.Option(None, "--pmax", help="ROI upper percentile."),
    preset: Optional[Literal["survey", "bone", "lung", "soft_tissue", "abdomen", "mediastinum"]] = typer.Option(
        "soft_tissue", "--preset", help="Windowing preset."
    ),
    clahe: float = typer.Option(0.0, "--clahe", help="16-bit CLAHE clip limit."),
    gamma: float = typer.Option(1.0, "--gamma", help="Gamma correction."),
    invert: bool = typer.Option(False, "--invert", help="Invert grayscale."),
    zoom: float = typer.Option(1.5, "--zoom", help="Zoom scale factor on detail panel."),
    circle: list[str] = typer.Option([], "--circle", help="cx,cy,r[:label[:color]]"),
    ellipse: list[str] = typer.Option([], "--ellipse", help="cx,cy,rx,ry[:label[:color]]"),
    box: list[str] = typer.Option([], "--box", help="x1,y1,x2,y2[:label[:color]]"),
    arrow: list[str] = typer.Option([], "--arrow", help="tail_x,tail_y,tip_x,tip_y[:label[:color]]"),
    caliper: list[str] = typer.Option([], "--caliper", help="x1,y1,x2,y2[:label[:color]]"),
    label: list[str] = typer.Option([], "--label", help="x,y,text[:color]"),
    cite_id: Optional[str] = typer.Option(None, "--id", help="Optional citation badge ID, e.g. C1."),
    pad: float = typer.Option(3.5, "--pad", help="Auto-crop padding multiplier around cited target(s)."),
    inset: bool = typer.Option(True, "--inset/--no-inset", help="Include full-frame overview locator panel."),
    scale_bar_mm: Optional[float] = typer.Option(None, "--scale-bar-mm", help="Draw mm scale bar."),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Render an auto-cropped visual citation figure with an overview locator panel."""
    specs: list[AnnotationSpec] = []
    for item in circle:
        nums, text, color = _split_coords_label_color(item, 3)
        specs.append(AnnotationSpec(kind="circle", points=[(nums[0], nums[1])], radius=nums[2], text=text, color=color))
    for item in ellipse:
        nums, text, color = _split_coords_label_color(item, 4)
        specs.append(AnnotationSpec(kind="ellipse", points=[(nums[0], nums[1])], rx=nums[2], ry=nums[3], text=text, color=color))
    for item in box:
        nums, text, color = _split_coords_label_color(item, 4)
        specs.append(AnnotationSpec(kind="box", points=[(nums[0], nums[1]), (nums[2], nums[3])], text=text, color=color))
    for item in arrow:
        nums, text, color = _split_coords_label_color(item, 4)
        specs.append(AnnotationSpec(kind="arrow", points=[(nums[0], nums[1]), (nums[2], nums[3])], text=text, color=color))
    for item in caliper:
        nums, text, color = _split_coords_label_color(item, 4)
        specs.append(AnnotationSpec(kind="caliper", points=[(nums[0], nums[1]), (nums[2], nums[3])], text=text, color=color))
    for item in label:
        parts = item.split(",", 2)
        if len(parts) < 3:
            raise typer.BadParameter(f"--label must be x,y,text[:color] (got {item!r})")
        lx, ly = float(parts[0].strip()), float(parts[1].strip())
        rest = parts[2]
        text_val, color = rest, "#00E5FF"
        if ":" in rest:
            maybe_t, maybe_c = rest.rsplit(":", 1)
            try:
                ImageColor.getrgb(maybe_c.strip())
                text_val, color = maybe_t, maybe_c.strip()
            except ValueError:
                pass
        specs.append(AnnotationSpec(kind="label", points=[(lx, ly)], text=text_val.strip(), color=color))

    loaded = load_dicom_view(dcm_path, cache_dir=cache_dir)
    params = RenderParams(
        crop=_parse_crop(crop),
        window_center=wc,
        window_width=ww,
        pmin=pmin,
        pmax=pmax,
        preset=preset,
        clahe_clip=clahe,
        gamma=gamma,
        invert=invert,
        zoom=zoom,
        grid=False,
    )
    res = render_citation_figure(
        loaded,
        out,
        params,
        specs,
        pad_scale=pad,
        inset=inset,
        scale_bar_mm=scale_bar_mm,
        cite_id=cite_id,
    )
    _json_out(asdict(res))


@app.command("report")
def report_cmd(
    markdown_path: Path = typer.Argument(..., help="Path to Markdown radiology report."),
    out: Optional[Path] = typer.Option(None, "--out", help="Output HTML path (defaults to <report>.html)."),
    study: Optional[Path] = typer.Option(None, "--study", help="Optional study directory to include DICOM summary table."),
    title: Optional[str] = typer.Option(None, "--title", help="Optional HTML document title."),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Compile a Markdown radiology report + local PNG figures into self-contained HTML."""
    views_meta = None
    if study is not None:
        dcms, _ = discover_study(study)
        views_meta = [load_dicom_view(d, cache_dir=cache_dir).meta for d in dcms]

    html_path = build_html_report(markdown_path, out, views_meta=views_meta, title=title)
    _json_out({"markdown_path": str(markdown_path), "html_path": str(html_path)})


@app.command("review")
def review_cmd(
    study_path: Path = typer.Argument(..., help="Study directory or single .dcm file to review."),
    model: str = typer.Option("gpt-4o", "--model", help="Model name (e.g. gpt-4o, gpt-4.1, o3, gemini-2.5-pro)."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="API key (defaults to OPENAI_API_KEY env var)."),
    base_url: Optional[str] = typer.Option(
        None, "--base-url", help="Optional OpenAI-compatible base URL (defaults to OPENAI_BASE_URL env var)."
    ),
    reasoning_effort: Optional[Literal["low", "medium", "high"]] = typer.Option(
        None, "--reasoning-effort", help="Optional reasoning effort for reasoning models."
    ),
    chart: Optional[Path] = typer.Option(None, "--chart", help="Optional clinical chart file or directory."),
    out_dir: Optional[Path] = typer.Option(None, "--out-dir", help="Report output directory (default: reports/<study>)."),
    session_dir: Optional[Path] = typer.Option(
        None, "--session-dir", help="Working renders directory (default: sessions/<study>)."
    ),
    image_detail: Literal["auto", "low", "high"] = typer.Option("high", "--image-detail", help="Vision detail level."),
    dual_read: bool = typer.Option(
        False,
        "--dual-read",
        help="Run 2 blind parallel readers + 1 neutral inconsistency follow-up + final citation synthesis.",
    ),
    prompt: Optional[str] = typer.Option(None, "--prompt", help="Optional extra instructions for the review."),
    cache_dir: Path = typer.Option(Path(".xray_cache"), "--cache-dir", help="16-bit pixel cache directory."),
) -> None:
    """Run an uncapped iterative radiology review using an OpenAI or OpenAI-compatible API key."""
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not resolved_key:
        typer.echo("Missing API key: pass --api-key or set the OPENAI_API_KEY environment variable.", err=True)
        raise typer.Exit(code=2)

    slug = study_path.stem if study_path.is_file() else study_path.name
    final_out = out_dir or (Path("reports") / slug)
    final_session = session_dir or (Path("sessions") / f"{slug}_api")

    cfg = ReviewRunConfig(
        study_path=study_path,
        out_dir=final_out,
        session_dir=final_session,
        cache_dir=cache_dir,
        chart_path=chart,
        model=model,
        api_key=resolved_key,
        base_url=base_url,
        reasoning_effort=reasoning_effort,
        image_detail=image_detail,
        prompt_extra=prompt,
    )
    res = run_dual_read_review(cfg) if dual_read else run_api_review(cfg)
    _json_out(asdict(res))
