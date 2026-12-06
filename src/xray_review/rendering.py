from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xray_review.models import CropBox, LoadedView, RenderParams, RenderResult, ROIStats

_PRESET_PERCENTILES: dict[str, tuple[float, float]] = {
    "survey": (1.0, 99.5),
    "lung": (2.0, 92.0),
    "soft_tissue": (10.0, 92.0),
    "abdomen": (10.0, 92.0),
    "mediastinum": (30.0, 96.0),
    "bone": (45.0, 99.8),
}

_COLORMAPS: dict[str, int] = {
    "bone": cv2.COLORMAP_BONE,
    "inferno": cv2.COLORMAP_INFERNO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "turbo": cv2.COLORMAP_TURBO,
}

_STATS_PERCENTILES = [1, 5, 25, 50, 75, 90, 95, 99]


def _clamp_crop(crop: CropBox | None, width: int, height: int) -> CropBox:
    if crop is None:
        return CropBox(0, 0, width, height)
    x0 = max(0, crop.x)
    y0 = max(0, crop.y)
    x1 = min(width, crop.x + crop.w)
    y1 = min(height, crop.y + crop.h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Clamped crop is empty for {width}x{height} image: {crop}")
    return CropBox(x0, y0, x1 - x0, y1 - y0)


def _resolve_window(roi: np.ndarray, params: RenderParams) -> tuple[float, float]:
    if (params.window_center is None) != (params.window_width is None):
        raise ValueError("Both window_center and window_width must be provided together.")
    if params.window_center is not None and params.window_width is not None:
        half = max(params.window_width, 1.0) / 2.0
        return params.window_center - half, params.window_center + half

    if (params.pmin is None) != (params.pmax is None):
        raise ValueError("Both pmin and pmax must be provided together.")
    if params.pmin is not None and params.pmax is not None:
        if params.pmin >= params.pmax:
            raise ValueError("pmin must be strictly less than pmax.")
        low, high = np.percentile(roi, [params.pmin, params.pmax])
        return float(low), float(max(high, low + 1.0))

    preset = params.preset or "survey"
    p_low, p_high = _PRESET_PERCENTILES[preset]
    if preset != "survey" and roi.size >= 64:
        # Detect bimodal dark air/collimator plateau via Otsu threshold so tight tissue crops are never trimmed
        r_min, r_max = float(roi.min()), float(roi.max())
        if r_max > r_min + 1.0:
            scaled = np.clip((roi - np.float32(r_min)) / np.float32(r_max - r_min) * 255.0, 0, 255).astype(np.uint8)
            otsu_u8, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            t_otsu = r_min + (float(otsu_u8) / 255.0) * (r_max - r_min)
            low_mask = roi <= t_otsu
            low_frac = float(low_mask.mean())
            if 0.12 <= low_frac <= 0.85:
                bg = roi[low_mask]
                fg = roi[~low_mask]
                std_low = float(bg.std())
                mean_gap = float(fg.mean()) - float(bg.mean())
                p_span = float(np.percentile(roi, 95.0) - np.percentile(roi, 5.0))
                if std_low < 0.10 * max(p_span, 1.0) and mean_gap > 3.5 * max(std_low, 1.0):
                    low, high = np.percentile(fg, [p_low, p_high])
                    return float(low), float(max(high, low + 1.0))

    low, high = np.percentile(roi, [p_low, p_high])
    return float(low), float(max(high, low + 1.0))


def _choose_grid_step(span: int) -> int:
    for step in (25, 50, 100, 200, 250, 500):
        if span / step <= 12:
            return step
    return 500


def _load_grid_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _add_coordinate_grid(
    rgb: np.ndarray,
    crop: CropBox,
    scale_x: float,
    scale_y: float,
    grid_step: int | None,
) -> tuple[np.ndarray, int, int]:
    gutter_left = 64
    gutter_top = 42
    h, w = rgb.shape[:2]
    canvas = Image.new("RGB", (w + gutter_left, h + gutter_top), (18, 22, 28))
    canvas.paste(Image.fromarray(rgb), (gutter_left, gutter_top))

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(canvas)
    font = _load_grid_font(14)

    step = grid_step or _choose_grid_step(max(crop.w, crop.h))

    # Vertical lines (X source coordinates)
    first_x = ((crop.x + step - 1) // step) * step
    for sx in range(first_x, crop.x + crop.w + 1, step):
        cx = int(round(gutter_left + (sx - crop.x) * scale_x))
        if gutter_left <= cx < canvas.width:
            draw_ov.line([(cx, gutter_top), (cx, canvas.height)], fill=(0, 229, 255, 70), width=1)
            draw.line([(cx, gutter_top - 7), (cx, gutter_top)], fill=(0, 229, 255), width=2)
            draw.text((cx + 3, 12), str(sx), fill=(225, 242, 255), font=font)

    # Horizontal lines (Y source coordinates)
    first_y = ((crop.y + step - 1) // step) * step
    for sy in range(first_y, crop.y + crop.h + 1, step):
        cy = int(round(gutter_top + (sy - crop.y) * scale_y))
        if gutter_top <= cy < canvas.height:
            draw_ov.line([(gutter_left, cy), (canvas.width, cy)], fill=(0, 229, 255, 70), width=1)
            draw.line([(gutter_left - 7, cy), (gutter_left, cy)], fill=(0, 229, 255), width=2)
            draw.text((6, max(gutter_top, cy - 8)), str(sy), fill=(225, 242, 255), font=font)

    draw.text((6, 10), "x/y", fill=(0, 229, 255), font=font)
    composited = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    return np.asarray(composited), gutter_left, gutter_top


def render_view_to_array(
    view: LoadedView,
    params: RenderParams,
) -> tuple[np.ndarray, CropBox, ROIStats, float, float]:
    """Render a 16-bit view crop to an 8-bit RGB array without coordinate rulers."""
    if params.gamma <= 0.0:
        raise ValueError("gamma must be > 0.")
    if params.zoom <= 0.0:
        raise ValueError("zoom must be > 0.")
    if params.clahe_clip < 0.0:
        raise ValueError("clahe_clip must be >= 0.")
    if params.clahe_grid < 1:
        raise ValueError("clahe_grid must be >= 1.")

    crop = _clamp_crop(params.crop, view.meta.width, view.meta.height)
    roi = view.pixels[crop.y : crop.y + crop.h, crop.x : crop.x + crop.w]

    low, high = _resolve_window(roi, params)
    effective_gamma = 0.72 if (params.preset == "lung" and params.gamma == 1.0) else params.gamma
    clipped_black_pct = float((roi <= low).mean() * 100.0) if roi.size else 0.0
    clipped_white_pct = float((roi >= high).mean() * 100.0) if roi.size else 0.0
    pct_vals = np.percentile(roi, _STATS_PERCENTILES)
    roi_stats = ROIStats(
        crop=crop,
        min=float(roi.min()),
        max=float(roi.max()),
        mean=float(roi.mean()),
        std=float(roi.std()),
        percentiles={f"p{k}": float(v) for k, v in zip(_STATS_PERCENTILES, pct_vals)},
        effective_window_center=(low + high) / 2.0,
        effective_window_width=max(high - low, 1.0),
        bits_stored=view.meta.bits_stored,
        window_low=float(low),
        window_high=float(high),
        effective_gamma=float(effective_gamma),
        clipped_black_pct=clipped_black_pct,
        clipped_white_pct=clipped_white_pct,
    )

    norm = np.clip((roi - np.float32(low)) / np.float32(max(high - low, 1.0)), 0.0, 1.0)
    if effective_gamma != 1.0:
        norm = np.power(norm, np.float32(effective_gamma))

    if params.clahe_clip > 0.0:
        u16 = np.round(norm * 65535.0).astype(np.uint16)
        clahe = cv2.createCLAHE(
            clipLimit=float(params.clahe_clip),
            tileGridSize=(int(params.clahe_grid), int(params.clahe_grid)),
        )
        u16_eq = clahe.apply(u16)
        u8 = np.right_shift(u16_eq, 8).astype(np.uint8)
    else:
        u8 = np.round(norm * 255.0).astype(np.uint8)

    if params.invert:
        u8 = 255 - u8

    if params.colormap != "none":
        bgr = cv2.applyColorMap(u8, _COLORMAPS[params.colormap])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = np.stack([u8, u8, u8], axis=-1)

    target_w = max(1, int(round(crop.w * params.zoom)))
    target_h = max(1, int(round(crop.h * params.zoom)))
    if params.max_dim is not None and params.max_dim > 0 and max(target_w, target_h) > params.max_dim:
        factor = params.max_dim / float(max(target_w, target_h))
        target_w = max(1, int(round(target_w * factor)))
        target_h = max(1, int(round(target_h * factor)))

    if target_w != crop.w or target_h != crop.h:
        interp = cv2.INTER_CUBIC if target_w > crop.w else cv2.INTER_AREA
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=interp)

    scale_x = target_w / float(crop.w)
    scale_y = target_h / float(crop.h)
    return rgb, crop, roi_stats, scale_x, scale_y


def render_dicom_view(
    view: LoadedView,
    output_path: Path,
    params: RenderParams,
) -> RenderResult:
    """Render a 16-bit view crop to a lossless 8-bit PNG with optional source-pixel grid."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rgb, crop, roi_stats, scale_x, scale_y = render_view_to_array(view, params)
    offset_x, offset_y = 0, 0
    if params.grid:
        rgb, offset_x, offset_y = _add_coordinate_grid(rgb, crop, scale_x, scale_y, params.grid_step)

    Image.fromarray(rgb).save(output_path, format="PNG", compress_level=6)
    return RenderResult(
        output_path=output_path,
        source_crop=crop,
        image_width=int(rgb.shape[1]),
        image_height=int(rgb.shape[0]),
        canvas_offset_x=offset_x,
        canvas_offset_y=offset_y,
        scale_x=scale_x,
        scale_y=scale_y,
        roi_stats=roi_stats,
    )


def render_window_sweep(
    view: LoadedView,
    output_path: Path,
    *,
    crop: CropBox | None = None,
    clahe_clip: float = 0.0,
    zoom: float = 1.0,
    max_dim: int | None = 1100,
    grid: bool = True,
    grid_step: int | None = None,
) -> RenderResult:
    """Render a 2x2 multi-window contact sheet (soft_tissue, lung, bone, inverted) from 16-bit source."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    configs: list[tuple[str, RenderParams]] = [
        (
            "Soft Tissue",
            RenderParams(crop=crop, preset="soft_tissue", clahe_clip=clahe_clip, zoom=zoom, max_dim=max_dim, grid=grid, grid_step=grid_step),
        ),
        (
            "Lung",
            RenderParams(crop=crop, preset="lung", clahe_clip=clahe_clip, zoom=zoom, max_dim=max_dim, grid=grid, grid_step=grid_step),
        ),
        (
            "Bone",
            RenderParams(crop=crop, preset="bone", clahe_clip=clahe_clip, zoom=zoom, max_dim=max_dim, grid=grid, grid_step=grid_step),
        ),
        (
            "Inverted (Bone-Black)",
            RenderParams(crop=crop, preset="soft_tissue", clahe_clip=clahe_clip, invert=True, zoom=zoom, max_dim=max_dim, grid=grid, grid_step=grid_step),
        ),
    ]

    tiles: list[tuple[str, Image.Image]] = []
    first_crop: CropBox | None = None
    first_stats: ROIStats | None = None
    first_sx = 1.0
    first_sy = 1.0

    for label, params in configs:
        rgb, c_crop, stats, sx, sy = render_view_to_array(view, params)
        if first_crop is None:
            first_crop, first_stats, first_sx, first_sy = c_crop, stats, sx, sy
        if grid:
            rgb, _, _ = _add_coordinate_grid(rgb, c_crop, sx, sy, grid_step)
        tiles.append((label, Image.fromarray(rgb)))

    tile_w = max(im.width for _, im in tiles)
    tile_h = max(im.height for _, im in tiles)
    gap = 12
    header_h = 30
    font = _load_grid_font(15)

    canvas_w = gap * 3 + tile_w * 2
    canvas_h = gap * 3 + (tile_h + header_h) * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 18, 24))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, im) in enumerate(tiles):
        row, col = divmod(idx, 2)
        x0 = gap + col * (tile_w + gap)
        y0 = gap + row * (tile_h + header_h + gap)
        draw.text((x0 + 4, y0 + 6), label, fill=(230, 242, 255), font=font)
        canvas.paste(im, (x0, y0 + header_h))

    canvas.save(output_path, format="PNG", compress_level=6)
    assert first_crop is not None and first_stats is not None
    return RenderResult(
        output_path=output_path,
        source_crop=first_crop,
        image_width=canvas.width,
        image_height=canvas.height,
        canvas_offset_x=0,
        canvas_offset_y=0,
        scale_x=first_sx,
        scale_y=first_sy,
        roi_stats=first_stats,
    )


def _detect_foreground_bbox(pixels: np.ndarray) -> CropBox:
    h, w = pixels.shape[:2]
    r_min, r_max = float(pixels.min()), float(pixels.max())
    if r_max <= r_min + 1.0:
        return CropBox(0, 0, w, h)
    scaled = np.clip((pixels - np.float32(r_min)) / np.float32(r_max - r_min) * 255.0, 0, 255).astype(np.uint8)
    otsu_u8, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_otsu = r_min + (float(otsu_u8) / 255.0) * (r_max - r_min)
    low_mask = pixels <= t_otsu
    low_frac = float(low_mask.mean())
    if 0.10 <= low_frac <= 0.85:
        bg = pixels[low_mask]
        fg = pixels[~low_mask]
        std_low = float(bg.std())
        mean_gap = float(fg.mean()) - float(bg.mean())
        p_span = float(np.percentile(pixels, 95.0) - np.percentile(pixels, 5.0))
        if std_low < 0.12 * max(p_span, 1.0) and mean_gap > 3.0 * max(std_low, 1.0):
            ys, xs = np.nonzero(~low_mask)
            if xs.size > 0 and ys.size > 0:
                x0 = int(xs.min())
                x1 = int(xs.max()) + 1
                y0 = int(ys.min())
                y1 = int(ys.max()) + 1
                if (x1 - x0) >= 32 and (y1 - y0) >= 32:
                    return CropBox(x0, y0, x1 - x0, y1 - y0)
    return CropBox(0, 0, w, h)


def render_foreground_tiles(
    view: LoadedView,
    out_dir: Path,
    *,
    rows: int = 2,
    cols: int = 2,
    overlap: float = 0.15,
    preset: str = "soft_tissue",
    clahe_clip: float = 0.0,
    invert: bool = False,
    grid: bool = True,
    max_dim: int | None = 1400,
) -> list[RenderResult]:
    """Trim dark air margins and slice foreground anatomy into overlapping gridded tiles."""
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be >= 1.")
    if not (0.0 <= overlap < 0.5):
        raise ValueError("overlap must be in [0.0, 0.5).")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fg = _detect_foreground_bbox(view.pixels)

    step_w = fg.w / float(cols)
    step_h = fg.h / float(rows)
    pad_w = step_w * overlap
    pad_h = step_h * overlap

    results: list[RenderResult] = []
    for r in range(rows):
        for c in range(cols):
            tx0 = int(round(max(fg.x, fg.x + c * step_w - (pad_w if c > 0 else 0.0))))
            tx1 = int(round(min(fg.x + fg.w, fg.x + (c + 1) * step_w + (pad_w if c < cols - 1 else 0.0))))
            ty0 = int(round(max(fg.y, fg.y + r * step_h - (pad_h if r > 0 else 0.0))))
            ty1 = int(round(min(fg.y + fg.h, fg.y + (r + 1) * step_h + (pad_h if r < rows - 1 else 0.0))))
            tile_crop = CropBox(tx0, ty0, max(1, tx1 - tx0), max(1, ty1 - ty0))
            tile_path = out_dir / f"tile_r{r + 1}c{c + 1}_{preset}.png"
            res = render_dicom_view(
                view,
                tile_path,
                RenderParams(
                    crop=tile_crop,
                    preset=preset,  # type: ignore[arg-type]
                    clahe_clip=clahe_clip,
                    invert=invert,
                    grid=grid,
                    max_dim=max_dim,
                ),
            )
            results.append(res)
    return results
