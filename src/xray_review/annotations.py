from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

from xray_review.measurements import measure_distance
from xray_review.models import AnnotationSpec, CropBox, LoadedView, RenderParams, RenderResult
from xray_review.rendering import render_view_to_array


def _to_canvas(
    pt: tuple[float, float],
    crop: CropBox,
    scale_x: float,
    scale_y: float,
    ss: int,
) -> tuple[float, float]:
    return ((pt[0] - crop.x) * scale_x * ss, (pt[1] - crop.y) * scale_y * ss)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    anchor: tuple[float, float],
    text: str,
    color_rgba: tuple[int, int, int, int],
    font: ImageFont.ImageFont,
    canvas_w: int,
    canvas_h: int,
    ss: int,
) -> None:
    if not text:
        return
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x = 6 * ss
    pad_y = 3 * ss
    pw = tw + 2 * pad_x
    ph = th + 2 * pad_y

    margin = 4 * ss
    px = max(margin, min(anchor[0], canvas_w - pw - margin))
    py = max(margin, min(anchor[1], canvas_h - ph - margin))
    draw.rounded_rectangle(
        [px, py, px + pw, py + ph],
        radius=4 * ss,
        fill=(12, 16, 22, 215),
        outline=color_rgba,
        width=max(1, ss),
    )
    draw.text((px + pad_x, py + pad_y - bbox[1]), text, fill=(245, 248, 255, 255), font=font)


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    tail: tuple[float, float],
    tip: tuple[float, float],
    color_rgba: tuple[int, int, int, int],
    width: int,
    ss: int,
) -> None:
    draw.line([tail, tip], fill=color_rgba, width=width)
    dx = tip[0] - tail[0]
    dy = tip[1] - tail[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    ux, uy = dx / length, dy / length
    head_len = min(14.0 * ss, length * 0.45)
    head_w = 6.0 * ss
    bx = tip[0] - ux * head_len
    by = tip[1] - uy * head_len
    px, py = -uy * head_w, ux * head_w
    draw.polygon([tip, (bx + px, by + py), (bx - px, by - py)], fill=color_rgba)


def _draw_caliper(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color_rgba: tuple[int, int, int, int],
    width: int,
    ss: int,
) -> None:
    draw.line([p1, p2], fill=color_rgba, width=width)
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    nx, ny = -dy / length * (6.0 * ss), dx / length * (6.0 * ss)
    draw.line([(p1[0] - nx, p1[1] - ny), (p1[0] + nx, p1[1] + ny)], fill=color_rgba, width=width)
    draw.line([(p2[0] - nx, p2[1] - ny), (p2[0] + nx, p2[1] + ny)], fill=color_rgba, width=width)


def _annotation_scale(w: int, h: int) -> float:
    return max(1.0, min(2.4, max(w, h) / 750.0))


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _validate_annotation(ann: AnnotationSpec) -> None:
    if ann.kind == "circle":
        if not ann.points or ann.radius is None or ann.radius <= 0:
            raise ValueError("circle annotation requires 1 point and radius > 0.")
    elif ann.kind == "ellipse":
        if not ann.points or ann.rx is None or ann.rx <= 0 or ann.ry is None or ann.ry <= 0:
            raise ValueError("ellipse annotation requires 1 point and rx, ry > 0.")
    elif ann.kind in ("box", "arrow", "caliper"):
        if len(ann.points) < 2:
            raise ValueError(f"{ann.kind} annotation requires 2 points.")
    elif ann.kind == "label":
        if not ann.points or not (ann.text and ann.text.strip()):
            raise ValueError("label annotation requires 1 point and non-empty text.")


def render_annotated_figure(
    view: LoadedView,
    output_path: Path,
    params: RenderParams,
    annotations: list[AnnotationSpec],
    *,
    scale_bar_mm: float | None = None,
    title: str | None = None,
) -> RenderResult:
    """Render a clean 16-bit crop with anti-aliased source-coordinate annotations."""
    for ann in annotations:
        _validate_annotation(ann)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    clean_params = replace(params, grid=False)
    rgb, crop, roi_stats, scale_x, scale_y = render_view_to_array(view, clean_params)
    base_img = Image.fromarray(rgb).convert("RGBA")
    w, h = base_img.size

    ss = 2
    ui = _annotation_scale(w, h)
    overlay = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(int(round(13 * ui)) * ss)
    pill_offset = int(round(24 * ui)) * ss

    for ann in annotations:
        r, g, b = ImageColor.getrgb(ann.color)
        rgba = (r, g, b, 245)
        lw = max(1, int(round(ann.thickness * ui)) * ss)

        if ann.kind == "circle" and ann.points and ann.radius is not None:
            cx, cy = _to_canvas(ann.points[0], crop, scale_x, scale_y, ss)
            rx = ann.radius * scale_x * ss
            ry = ann.radius * scale_y * ss
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=rgba, width=lw)
            if ann.text:
                _draw_pill(draw, (cx - rx, cy - ry - pill_offset), ann.text, rgba, font, w * ss, h * ss, ss)

        elif ann.kind == "ellipse" and ann.points and ann.rx is not None and ann.ry is not None:
            cx, cy = _to_canvas(ann.points[0], crop, scale_x, scale_y, ss)
            rx = ann.rx * scale_x * ss
            ry = ann.ry * scale_y * ss
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=rgba, width=lw)
            if ann.text:
                _draw_pill(draw, (cx - rx, cy - ry - pill_offset), ann.text, rgba, font, w * ss, h * ss, ss)

        elif ann.kind == "box" and len(ann.points) >= 2:
            x1, y1 = _to_canvas(ann.points[0], crop, scale_x, scale_y, ss)
            x2, y2 = _to_canvas(ann.points[1], crop, scale_x, scale_y, ss)
            lx, rx_ = min(x1, x2), max(x1, x2)
            ty, by = min(y1, y2), max(y1, y2)
            draw.rectangle([lx, ty, rx_, by], outline=rgba, width=lw)
            if ann.text:
                _draw_pill(draw, (lx, ty - pill_offset), ann.text, rgba, font, w * ss, h * ss, ss)

        elif ann.kind == "arrow" and len(ann.points) >= 2:
            tail = _to_canvas(ann.points[0], crop, scale_x, scale_y, ss)
            tip = _to_canvas(ann.points[1], crop, scale_x, scale_y, ss)
            _draw_arrow(draw, tail, tip, rgba, lw, ss)
            if ann.text:
                _draw_pill(draw, (tail[0], tail[1] - int(round(12 * ui)) * ss), ann.text, rgba, font, w * ss, h * ss, ss)

        elif ann.kind == "caliper" and len(ann.points) >= 2:
            c1 = _to_canvas(ann.points[0], crop, scale_x, scale_y, ss)
            c2 = _to_canvas(ann.points[1], crop, scale_x, scale_y, ss)
            _draw_caliper(draw, c1, c2, rgba, lw, ss)
            label = ann.text
            if not label:
                dist = measure_distance(ann.points[0], ann.points[1], view.meta.spacing)
                if dist.distance_mm is not None:
                    suffix = "*" if dist.spacing_source == "ImagerPixelSpacing" else ""
                    label = f"{dist.distance_mm:.1f} mm{suffix}"
                else:
                    label = f"{dist.distance_px:.0f} px"
            mid = ((c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0 + int(round(8 * ui)) * ss)
            _draw_pill(draw, mid, label, rgba, font, w * ss, h * ss, ss)

        elif ann.kind == "label" and ann.points and ann.text:
            pt = _to_canvas(ann.points[0], crop, scale_x, scale_y, ss)
            _draw_pill(draw, pt, ann.text, rgba, font, w * ss, h * ss, ss)

    if scale_bar_mm is not None and view.meta.spacing.col_mm is not None:
        bar_px = (scale_bar_mm / view.meta.spacing.col_mm) * scale_x * ss
        if 8 * ss <= bar_px <= w * ss * 0.6:
            margin_x = int(round(16 * ui)) * ss
            margin_y = int(round(18 * ui)) * ss
            x2 = w * ss - margin_x
            x1 = x2 - bar_px
            y_bar = h * ss - margin_y
            draw.line([(x1 - 2 * ss, y_bar), (x2 + 2 * ss, y_bar)], fill=(12, 16, 22, 230), width=max(3, int(round(7 * ui))) * ss)
            draw.line([(x1, y_bar), (x2, y_bar)], fill=(255, 255, 255, 245), width=max(2, int(round(3 * ui))) * ss)
            suffix = "*" if view.meta.spacing.source == "ImagerPixelSpacing" else ""
            _draw_pill(
                draw,
                (x1, y_bar - int(round(28 * ui)) * ss),
                f"{scale_bar_mm:g} mm{suffix}",
                (255, 255, 255, 220),
                font,
                w * ss,
                h * ss,
                ss,
            )

    if title:
        _draw_pill(draw, (8 * ss, 8 * ss), title, (0, 229, 255, 230), font, w * ss, h * ss, ss)

    overlay_down = overlay.resize((w, h), Image.Resampling.LANCZOS)
    final = Image.alpha_composite(base_img, overlay_down).convert("RGB")
    final.save(output_path, format="PNG", compress_level=6)

    return RenderResult(
        output_path=output_path,
        source_crop=crop,
        image_width=w,
        image_height=h,
        canvas_offset_x=0,
        canvas_offset_y=0,
        scale_x=scale_x,
        scale_y=scale_y,
        roi_stats=roi_stats,
    )


def render_side_by_side(panels: list[tuple[Path, str]], output_path: Path) -> Path:
    """Combine 2-4 rendered PNG panels horizontally with uniform height and captions."""
    if not panels:
        raise ValueError("At least one panel is required.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    loaded_imgs = [(Image.open(p).convert("RGB"), caption) for p, caption in panels]
    target_h = max(img.height for img, _ in loaded_imgs)
    gap = 12
    header_h = 34
    font = _load_font(15)

    resized: list[tuple[Image.Image, str]] = []
    total_w = gap * (len(loaded_imgs) + 1)
    for img, caption in loaded_imgs:
        if img.height != target_h:
            new_w = max(1, int(round(img.width * (target_h / float(img.height)))))
            img = img.resize((new_w, target_h), Image.Resampling.LANCZOS)
        resized.append((img, caption))
        total_w += img.width

    canvas = Image.new("RGB", (total_w, target_h + header_h + gap), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    x_cursor = gap
    for img, caption in resized:
        draw.text((x_cursor + 4, 8), caption, fill=(235, 242, 250), font=font)
        canvas.paste(img, (x_cursor, header_h))
        x_cursor += img.width + gap

    canvas.save(output_path, format="PNG", compress_level=6)
    return output_path


def _auto_crop_for_annotations(
    annotations: list[AnnotationSpec],
    width: int,
    height: int,
    pad_scale: float = 3.5,
) -> CropBox:
    xs: list[float] = []
    ys: list[float] = []
    for ann in annotations:
        for px, py in ann.points:
            if ann.kind == "circle" and ann.radius is not None:
                xs.extend([px - ann.radius, px + ann.radius])
                ys.extend([py - ann.radius, py + ann.radius])
            elif ann.kind == "ellipse" and ann.rx is not None and ann.ry is not None:
                xs.extend([px - ann.rx, px + ann.rx])
                ys.extend([py - ann.ry, py + ann.ry])
            else:
                xs.append(px)
                ys.append(py)

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    span_w = max(max_x - min_x, 60.0) * pad_scale
    span_h = max(max_y - min_y, 60.0) * pad_scale
    target_w = min(float(width), max(span_w, 220.0))
    target_h = min(float(height), max(span_h, 220.0))

    x0 = int(round(max(0.0, min(cx - target_w / 2.0, width - target_w))))
    y0 = int(round(max(0.0, min(cy - target_h / 2.0, height - target_h))))
    return CropBox(x=x0, y=y0, w=int(round(target_w)), h=int(round(target_h)))


def render_citation_figure(
    view: LoadedView,
    output_path: Path,
    params: RenderParams,
    targets: list[AnnotationSpec],
    *,
    pad_scale: float = 3.5,
    inset: bool = True,
    scale_bar_mm: float | None = None,
    cite_id: str | None = None,
) -> RenderResult:
    """Render an auto-cropped citation figure with an optional full-frame overview locator panel."""
    if not targets:
        raise ValueError("At least one annotation target is required for a citation figure.")
    for ann in targets:
        _validate_annotation(ann)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    crop = params.crop or _auto_crop_for_annotations(targets, view.meta.width, view.meta.height, pad_scale=pad_scale)
    detail_params = replace(params, crop=crop, grid=False)
    badge = f"[{cite_id}]" if cite_id else None

    if not inset:
        return render_annotated_figure(
            view,
            output_path,
            detail_params,
            targets,
            scale_bar_mm=scale_bar_mm,
            title=badge,
        )

    tmp_detail = output_path.parent / f".tmp_detail_{output_path.name}"
    tmp_overview = output_path.parent / f".tmp_overview_{output_path.name}"
    try:
        detail_res = render_annotated_figure(
            view,
            tmp_detail,
            detail_params,
            targets,
            scale_bar_mm=scale_bar_mm,
            title=badge,
        )
        locator_box = AnnotationSpec(
            kind="box",
            points=[
                (float(detail_res.source_crop.x), float(detail_res.source_crop.y)),
                (
                    float(detail_res.source_crop.x + detail_res.source_crop.w),
                    float(detail_res.source_crop.y + detail_res.source_crop.h),
                ),
            ],
            text=badge,
            color="#00E5FF",
            thickness=4,
        )
        render_annotated_figure(
            view,
            tmp_overview,
            RenderParams(preset="survey", max_dim=900, grid=False),
            [locator_box],
        )
        detail_caption = f"Zoomed Detail [{cite_id}]" if cite_id else "Zoomed Detail"
        render_side_by_side(
            [(tmp_overview, f"Overview ({view.meta.view_name})"), (tmp_detail, detail_caption)],
            output_path,
        )
        final_w, final_h = Image.open(output_path).size
        return RenderResult(
            output_path=output_path,
            source_crop=detail_res.source_crop,
            image_width=final_w,
            image_height=final_h,
            canvas_offset_x=0,
            canvas_offset_y=0,
            scale_x=detail_res.scale_x,
            scale_y=detail_res.scale_y,
            roi_stats=detail_res.roi_stats,
        )
    finally:
        tmp_detail.unlink(missing_ok=True)
        tmp_overview.unlink(missing_ok=True)
