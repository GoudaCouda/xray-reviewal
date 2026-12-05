# Iterative Veterinary X-Ray Reviewal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a `uv`-managed Python CLI (`uv run xray ...`), local 16-bit DICOM caching/rendering/measurement/annotation/reporting library, and agent radiology review skill so an agent can iteratively examine DICOM radiographs and compile annotated radiology reports.

**Architecture:** A modular Python package (`src/xray_review/`) decodes 16-bit DICOM files (including Lossless JPEG 2000 via `pydicom` + `Pillow`) once into a SHA-256/mtime-keyed `.xray_cache/`, keeping source `.dcm` files strictly read-only. Every CLI render, measurement, and publication annotation operates in unified full-resolution source DICOM pixel coordinates `(x, y)` directly from the cached 16-bit array, while `.agents/skills/xray-review/SKILL.md` and `AGENTS.md` guide the agent through a 4-pass blind-then-chart-correlated radiology review and visual annotation verification gate.

**Tech Stack:** Python `>=3.12` (`3.13.7` installed), `uv`, `pydicom>=3.0`, `Pillow>=11.0` (OpenJPEG `jpg_2000` built-in), `numpy>=2.0`, `opencv-python-headless>=4.10`, `typer>=0.12`, `jinja2>=3.1`, `markdown>=3.7`, `pytest>=8.3`.

**Spec:** `docs/superpowers/specs/2026-12-05-xray-reviewal-design.md`

## Global Constraints

- Platform: Windows, PowerShell (`pwsh`), Python `3.13.7`, `uv 0.7.13`.
- **Never** modify, overwrite, or resave `.dcm` files under `xrays/`.
- **Never** apply contrast/window tweaks on top of previously exported 8-bit PNGs—every render and annotation must originate from the cached 16-bit pixel array.
- Unified coordinate system: every crop box, grid/ruler tick mark, measurement, and annotation uses **full-resolution source DICOM pixel coordinates `(x, y)`** (`0..width`, `0..height`, top-left origin `(0, 0)`).
- Decode `DX`/`CR` projection radiographs including Lossless JPEG 2000 (`1.2.840.10008.1.2.4.90`) 16-bit `MONOCHROME1` and `MONOCHROME2` files.
- `PixelSpacing` is preferred; when falling back to `ImagerPixelSpacing` (e.g., `0.139\0.139` mm in Tootsie's Sound SmartDR files), always attach an explicit detector-plane radiographic magnification caveat.
- Clinical charts (`.md`, `.txt`, `.pdf`, `.json`, images) are discovered as paths by `inspect` (`xrays/<Patient>/chart/` or `<study_dir>/chart/` or `--chart`) and read directly by the agent's multimodal `read_file` tool—no PDF/OCR libraries in `pyproject.toml`.
- `.gitignore` must keep `xrays/`, `reports/`, `sessions/`, `.xray_cache/`, `.venv/`, and `mitm_mcp_traffic.db` excluded from git commits.

## Review Focus

1. **`MONOCHROME1` polarity radiographs** — Some veterinary CR/DX systems store bone as low pixel values (`MONOCHROME1`); `dicom_io` must invert `MONOCHROME1` during 16-bit standardization so bone renders bright white by default (matching `MONOCHROME2`) and `--invert` flips consistently to bone-black. *(Tested in Task 1: `test_monochrome1_normalized_to_bright_bone`)*
2. **Collimator borders and metal lead markers (`R`/`L`) skewing auto-windowing** — Full-frame veterinary radiographs contain dark unexposed borders and ultra-bright lead markers; ROI-percentile windowing and presets must compute percentiles within the requested crop (and exclude extreme tails) so soft-tissue contrast inside a crop is never flattened by outside borders/markers. *(Tested in Task 2: `test_roi_windowing_ignores_outside_collimator_and_marker_extremes`)*
3. **Out-of-bounds crop boxes and edge-crossing annotations** — An agent reading margin rulers near borders may request `x < 0`, `x + w > width`, or a circle extending slightly outside a crop; crops must clamp cleanly to `[0..width, 0..height]` while preserving exact source-pixel coordinates, and edge-crossing annotations must clip cleanly without crashing or shifting coordinates. *(Tested in Task 2: `test_crop_clamps_out_of_bounds_preserving_source_coords` and Task 4: `test_annotation_partially_outside_crop_clips_cleanly`)*
4. **DICOM `[row_spacing, col_spacing]` order and missing spacing tags** — DICOM `PixelSpacing`/`ImagerPixelSpacing` stores `[dy_mm, dx_mm]` (row spacing first, column spacing second) and legacy CR studies may omit both tags; `measurements` must multiply `Δy * row_mm` and `Δx * col_mm` (never swapped) and return `distance_mm=None` with a clear note when both tags are absent. *(Tested in Task 3: `test_anisotropic_and_missing_pixel_spacing`)*
5. **Windows backslash figure paths and missing figure files in `report.md`** — On Windows, Markdown links may contain `figures\crop1.png` or point to a typoed filename; `reporting` must normalize `\` to `/` when resolving local PNGs for base64 embedding and raise `FileNotFoundError` naming any missing local figure rather than silently producing a broken `report.html`. *(Tested in Task 5: `test_report_normalizes_backslash_paths_and_errors_on_missing_figure`)*

## File Structure

- `pyproject.toml` — `uv` project configuration, dependencies, `pytest` config, and `xray = "xray_review.cli:app"` entrypoint.
- `src/xray_review/__init__.py` — Package exports and version.
- `src/xray_review/models.py` — Shared dataclasses (`SpacingInfo`, `ViewMetadata`, `LoadedView`, `CropBox`, `RenderParams`, `ROIStats`, `RenderResult`, `DistanceResult`, `RatioResult`, `VHSResult`, `AnnotationSpec`).
- `src/xray_review/dicom_io.py` — Read-only DICOM header/pixel loader, `RescaleSlope`/`RescaleIntercept` + `MONOCHROME1`→`MONOCHROME2` standardization, `.xray_cache/` `.npy`+`.json` persistence, study directory scanner, and clinical chart path discovery.
- `src/xray_review/rendering.py` — 16-bit crop, window/level, ROI-percentile auto-window, presets (`survey`, `bone`, `lung`, `soft_tissue`, `abdomen`), CLAHE, gamma, invert, colormaps, zoom, unified source-pixel coordinate rulers/grid, ROI stats, and lossless 8-bit PNG writer.
- `src/xray_review/measurements.py` — Pixel + detector-plane `mm` point-to-point distance, two-segment dimensionless ratio, and Vertebral Heart Score (VHS) calculation.
- `src/xray_review/annotations.py` — Publication-grade clean 16-bit crop renderer with source-coordinate `circle`, `ellipse`, `box`, `arrow`, `caliper`, `label` callouts, optional `mm` scale bar, and `side_by_side` multi-panel figure builder.
- `src/xray_review/reporting.py` — Markdown-to-standalone-HTML compiler with base64 PNG embedding, clinical header table, print stylesheet, and veterinary disclaimer banner.
- `src/xray_review/cli.py` — `typer` CLI implementing `inspect`, `render`, `measure`, `annotate`, and `report` with JSON stdout output.
- `.agents/skills/xray-review/SKILL.md` — Iterative 4-pass veterinary radiology review skill with blind-first sweep, multimodal chart correlation, and annotation visual verification rules.
- `AGENTS.md` — Repo-level quickstart and radiology review guardrails for any coding agent entering the workspace.
- `tests/conftest.py` — Synthetic 16-bit DICOM generator fixtures (`MONOCHROME2`, `MONOCHROME1`, spacing variants).
- `tests/test_dicom_io.py`, `tests/test_rendering.py`, `tests/test_measurements.py`, `tests/test_annotations.py`, `tests/test_reporting.py`, `tests/test_cli_and_smoke.py` — Per-module TDD suites + read-only smoke test against `xrays/Tootsie_Boos/20261205/`.

---

### Task 1: Project Scaffolding, Read-Only DICOM Loader & 16-bit Cache

**Files:**
- Create: `pyproject.toml`
- Create: `src/xray_review/__init__.py`
- Create: `src/xray_review/models.py`
- Create: `src/xray_review/dicom_io.py`
- Test: `tests/conftest.py`
- Test: `tests/test_dicom_io.py`

**Interfaces:**
- Consumes: Raw `.dcm` files on disk.
- Produces:
  - `SpacingInfo(row_mm: float | None, col_mm: float | None, source: Literal["PixelSpacing", "ImagerPixelSpacing", "none"], magnification_caveat: str | None)`
  - `ViewMetadata(view_id: str, dcm_path: Path, width: int, height: int, bits_stored: int, photometric: str, view_name: str, patient_name: str, patient_id: str, patient_dob: str, patient_sex: str, patient_weight_kg: float | None, species: str, study_date: str, kvp: float | None, window_center: float | None, window_width: float | None, spacing: SpacingInfo, intensity_percentiles: dict[str, float])`
  - `LoadedView(meta: ViewMetadata, pixels: np.ndarray)` — `pixels` is 2D `float32` `(height, width)` after `RescaleSlope`/`RescaleIntercept` and `MONOCHROME1` polarity inversion so higher values always mean denser/brighter tissue.
  - `load_dicom_view(dcm_path: Path, cache_dir: Path = Path(".xray_cache")) -> LoadedView`
  - `discover_study(target: Path, chart_path: Path | None = None) -> tuple[list[Path], list[Path]]` — returns `(sorted_dcm_paths, discovered_chart_paths)` searching `--chart`, `<study_dir>/chart/`, and `<study_dir.parent>/chart/`.

- [ ] **Step 1: Create `pyproject.toml`, package skeleton, and failing `tests/test_dicom_io.py`**

Configure `pyproject.toml` with `name = "xray-review"`, `requires-python = ">=3.12"`, dependencies `pydicom>=3.0`, `Pillow>=11.0`, `numpy>=2.0`, `opencv-python-headless>=4.10`, `typer>=0.12`, `jinja2>=3.1`, `markdown>=3.7`, dev dependency `pytest>=8.3`, `[project.scripts] xray = "xray_review.cli:app"`, and `[build-system]` using `hatchling`. Run `uv sync --dev`.

In `tests/conftest.py`, add helper `make_synthetic_dcm(path: Path, pixels: np.ndarray, *, photometric: str = "MONOCHROME2", pixel_spacing: tuple[float, float] | None = None, imager_spacing: tuple[float, float] | None = (0.139, 0.139), view_desc: str = "U_WHOLE_BODY_VD") -> Path` writing a valid Explicit VR Little Endian 16-bit `.dcm` via `pydicom`.

In `tests/test_dicom_io.py`, write tests:
```python
def test_load_dicom_view_caches_and_never_touches_source(tmp_path):
    arr = np.linspace(1000, 50000, 120 * 160, dtype=np.uint16).reshape(120, 160)
    dcm = make_synthetic_dcm(tmp_path / "study" / "v1.dcm", arr)
    before_bytes = dcm.read_bytes()
    cache_dir = tmp_path / ".xray_cache"

    loaded1 = load_dicom_view(dcm, cache_dir=cache_dir)
    assert loaded1.pixels.shape == (120, 160)
    assert loaded1.meta.width == 160 and loaded1.meta.height == 120
    assert loaded1.meta.spacing.source == "ImagerPixelSpacing"
    assert loaded1.meta.spacing.row_mm == pytest.approx(0.139)
    assert "magnification" in (loaded1.meta.spacing.magnification_caveat or "").lower()
    assert any(cache_dir.glob("*.npy"))
    assert dcm.read_bytes() == before_bytes

    loaded2 = load_dicom_view(dcm, cache_dir=cache_dir)
    np.testing.assert_allclose(loaded1.pixels, loaded2.pixels)


def test_monochrome1_normalized_to_bright_bone(tmp_path):
    # In MONOCHROME1, low raw values = dense bone; loader must invert so bone has higher standardized intensity
    raw = np.array([[100, 40000]], dtype=np.uint16)
    dcm = make_synthetic_dcm(tmp_path / "m1.dcm", raw, photometric="MONOCHROME1")
    loaded = load_dicom_view(dcm, cache_dir=tmp_path / "cache")
    assert loaded.pixels[0, 0] > loaded.pixels[0, 1]


def test_discover_study_finds_parent_and_study_charts(tmp_path):
    patient_dir = tmp_path / "xrays" / "Tootsie"
    study_dir = patient_dir / "20261205"
    make_synthetic_dcm(study_dir / "a.dcm", np.zeros((32, 32), dtype=np.uint16))
    (patient_dir / "chart").mkdir(parents=True)
    chart_pdf = patient_dir / "chart" / "labs.pdf"
    chart_pdf.write_bytes(b"%PDF-1.4")
    dcms, charts = discover_study(study_dir)
    assert len(dcms) == 1
    assert chart_pdf in charts
```

- [ ] **Step 2: Run `uv run pytest tests/test_dicom_io.py -v` to verify failure**

Run: `uv run pytest tests/test_dicom_io.py -v`
Expected: FAIL (`ImportError` / missing `dicom_io` functions).

- [ ] **Step 3: Implement `models.py` and `dicom_io.py`**

Implement dataclasses in `src/xray_review/models.py` and `load_dicom_view` + `discover_study` in `src/xray_review/dicom_io.py`:
- Key cache entries by `sha256(f"{dcm_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}")[:20]`, saving `<key>.npy` (`float32`) and `<key>.json` (`ViewMetadata`).
- Apply `float32(pixel_array) * slope + intercept`; if `PhotometricInterpretation == "MONOCHROME1"`, transform `pixels = pixels.max() + pixels.min() - pixels` so higher intensity always represents radiopaque/bright bone.
- Check `(0028,0030) PixelSpacing` first (`magnification_caveat=None`), then `(0018,1164) ImagerPixelSpacing` (`magnification_caveat="Detector-plane spacing (ImagerPixelSpacing); true anatomical size is smaller due to X-ray beam divergence/magnification."`), else `"none"`.
- Compute `intensity_percentiles` (`p0`, `p1`, `p5`, `p25`, `p50`, `p75`, `p95`, `p99`, `p100`) on `pixels`.
- Assign clean deterministic `view_id` (e.g., slugified `SeriesDescription` / `ViewPosition` + short index like `01_u_whole_body_lat_right`).

- [ ] **Step 4: Run `uv run pytest tests/test_dicom_io.py -v` to verify pass**

Run: `uv run pytest tests/test_dicom_io.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```powershell
git add pyproject.toml uv.lock src/xray_review/__init__.py src/xray_review/models.py src/xray_review/dicom_io.py tests/conftest.py tests/test_dicom_io.py
git commit -m "feat: add read-only 16-bit DICOM loader and disk cache"
```

---

### Task 2: 16-bit Rendering Engine & Unified Source-Coordinate Grid

**Files:**
- Modify: `src/xray_review/models.py`
- Create: `src/xray_review/rendering.py`
- Test: `tests/test_rendering.py`

**Interfaces:**
- Consumes: `LoadedView` from `dicom_io.py`.
- Produces:
  - `CropBox(x: int, y: int, w: int, h: int)`
  - `RenderParams(crop: CropBox | None = None, window_center: float | None = None, window_width: float | None = None, pmin: float | None = None, pmax: float | None = None, preset: Literal["survey", "bone", "lung", "soft_tissue", "abdomen"] | None = None, clahe_clip: float = 0.0, clahe_grid: int = 8, gamma: float = 1.0, invert: bool = False, colormap: Literal["none", "bone", "inferno", "viridis", "turbo"] = "none", zoom: float = 1.0, max_dim: int | None = 2200, grid: bool = False, grid_step: int | None = None)`
  - `ROIStats(crop: CropBox, min: float, max: float, mean: float, std: float, percentiles: dict[str, float], effective_window_center: float, effective_window_width: float)`
  - `RenderResult(output_path: Path, source_crop: CropBox, image_width: int, image_height: int, canvas_offset_x: int, canvas_offset_y: int, scale_x: float, scale_y: float, roi_stats: ROIStats)`
  - `render_view_to_array(view: LoadedView, params: RenderParams) -> tuple[np.ndarray, CropBox, ROIStats, float, float]` — returns `(rgb_uint8_no_rulers, clamped_crop, roi_stats, scale_x, scale_y)` for reuse by `annotations.py`.
  - `render_dicom_view(view: LoadedView, output_path: Path, params: RenderParams) -> RenderResult`

- [ ] **Step 1: Write failing `tests/test_rendering.py`**

```python
def test_roi_windowing_ignores_outside_collimator_and_marker_extremes(tmp_path):
    # Background border = 16000, soft tissue ROI (40..120, 40..120) = 24000..26000, lead marker at (10,10) = 65000
    img = np.full((160, 160), 16000, dtype=np.uint16)
    yy, xx = np.meshgrid(np.linspace(24000, 26000, 80), np.linspace(24000, 26000, 80), indexing="ij")
    img[40:120, 40:120] = ((yy + xx) / 2).astype(np.uint16)
    img[5:15, 5:15] = 65000
    dcm = make_synthetic_dcm(tmp_path / "collimated.dcm", img)
    view = load_dicom_view(dcm, cache_dir=tmp_path / "cache")

    out_png = tmp_path / "roi.png"
    res = render_dicom_view(
        view,
        out_png,
        RenderParams(crop=CropBox(40, 40, 80, 80), preset="soft_tissue", grid=False),
    )
    rendered = np.asarray(Image.open(out_png).convert("L"))
    # Dynamic range inside crop must span wide 8-bit contrast (>150 gray levels), not crushed by 16000/65000 outside
    assert int(rendered.max()) - int(rendered.min()) > 150
    assert res.source_crop == CropBox(40, 40, 80, 80)


def test_crop_clamps_out_of_bounds_preserving_source_coords(tmp_path):
    img = np.arange(100 * 120, dtype=np.uint16).reshape(100, 120)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "c.dcm", img), cache_dir=tmp_path / "cache")
    res = render_dicom_view(
        view,
        tmp_path / "clamped.png",
        RenderParams(crop=CropBox(-20, 70, 80, 90), grid=True),
    )
    assert res.source_crop == CropBox(0, 70, 60, 30)
    assert (tmp_path / "clamped.png").exists()
    # Grid margins add top/left ruler gutters while recording exact canvas_offset
    assert res.canvas_offset_x > 0 and res.canvas_offset_y > 0


def test_clahe_invert_and_empty_crop_error(tmp_path):
    img = np.linspace(18000, 42000, 100 * 100, dtype=np.uint16).reshape(100, 100)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "x.dcm", img), cache_dir=tmp_path / "cache")
    normal, *_ = render_view_to_array(view, RenderParams(preset="bone", clahe_clip=2.0, invert=False))
    inv, *_ = render_view_to_array(view, RenderParams(preset="bone", clahe_clip=2.0, invert=True))
    assert normal[0, 0, 0] < normal[-1, -1, 0]
    assert inv[0, 0, 0] > inv[-1, -1, 0]

    with pytest.raises(ValueError, match="empty"):
        render_view_to_array(view, RenderParams(crop=CropBox(500, 500, 50, 50)))
```

- [ ] **Step 2: Run `uv run pytest tests/test_rendering.py -v` to verify failure**

Run: `uv run pytest tests/test_rendering.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'xray_review.rendering'`).

- [ ] **Step 3: Implement `rendering.py`**

Implement `render_view_to_array` and `render_dicom_view`:
- Clamp `CropBox(x, y, w, h)` via `x0 = max(0, x)`, `y0 = max(0, y)`, `x1 = min(width, x + w)`, `y1 = min(height, y + h)`; raise `ValueError("Clamped crop is empty")` if `x1 <= x0 or y1 <= y0`.
- Compute `ROIStats` directly on `roi = view.pixels[y0:y1, x0:x1]`.
- Window resolution priority:
  1. Explicit `window_center` + `window_width`.
  2. Explicit `pmin` + `pmax` percentiles on `roi`.
  3. Named `preset` computed on foreground pixels of `roi` (excluding bottom air plateau `< percentile(roi, 5)` when `roi` spans wide background + body, or full `roi` when already tightly cropped):
     - `"survey"` (default when nothing specified): `(p1, p99.5)` of `roi`
     - `"lung"`: `(p2, p65)` — expands radiolucent pulmonary parenchyma & airways
     - `"soft_tissue"` / `"abdomen"`: `(p10, p92)` — maximizes organ serosal margins & soft-tissue density gradients
     - `"bone"`: `(p45, p99.8)` — resolves cortical/trabecular bone & vertebral endplates without blooming
- Map `[low, high]` linearly to `[0.0, 1.0]`, apply `gamma` (`val ** gamma`), scale to `uint16` (`0..65535`) when `clahe_clip > 0` so `cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid)).apply(u16)` operates at full **16-bit** precision before mapping down to `uint8` (`0..255`)!
- Apply `invert` (`255 - u8`), optional OpenCV colormap (`COLORMAP_BONE`, `COLORMAP_INFERNO`, `COLORMAP_VIRIDIS`, `COLORMAP_TURBO`), and `zoom` / `max_dim` resize (`cv2.INTER_CUBIC` upscaling, `cv2.INTER_AREA` downscaling).
- When `grid=True`, add top (`40px`) and left (`56px`) dark ruler gutters (`canvas_offset_x=56, canvas_offset_y=40`), draw subtle dashed/semi-transparent grid lines across the image, and print crisp **source DICOM `(x, y)`** coordinate numbers (`x0 + ...`, `y0 + ...`) at an auto-chosen clean step (`50`, `100`, `200`, or `250` source pixels). Save lossless PNG (`compress_level=6`).

- [ ] **Step 4: Run `uv run pytest tests/test_rendering.py -v` to verify pass**

Run: `uv run pytest tests/test_rendering.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```powershell
git add src/xray_review/models.py src/xray_review/rendering.py tests/test_rendering.py
git commit -m "feat: add 16-bit windowing, CLAHE renderer, and source-pixel coordinate grid"
```

---

### Task 3: Radiographic Measurements & Vertebral Heart Score (VHS)

**Files:**
- Modify: `src/xray_review/models.py`
- Create: `src/xray_review/measurements.py`
- Test: `tests/test_measurements.py`

**Interfaces:**
- Consumes: `SpacingInfo` from `models.py`.
- Produces:
  - `DistanceResult(p1: tuple[float, float], p2: tuple[float, float], dx_px: float, dy_px: float, distance_px: float, distance_mm: float | None, spacing_source: str, caveat: str | None)`
  - `RatioResult(numerator_px: float, denominator_px: float, numerator_mm: float | None, denominator_mm: float | None, ratio: float, label: str)`
  - `VHSResult(long_axis_mm_or_px: float, short_axis_mm_or_px: float, t4_vertebra_unit_mm_or_px: float, long_axis_v: float, short_axis_v: float, vhs: float, method_note: str)`
  - `measure_distance(p1: tuple[float, float], p2: tuple[float, float], spacing: SpacingInfo) -> DistanceResult`
  - `measure_ratio(num_p1: tuple[float, float], num_p2: tuple[float, float], den_p1: tuple[float, float], den_p2: tuple[float, float], spacing: SpacingInfo, label: str = "ratio") -> RatioResult`
  - `compute_vhs(*, long_p1: tuple[float, float], long_p2: tuple[float, float], short_p1: tuple[float, float], short_p2: tuple[float, float], spine_points: list[tuple[float, float]], spacing: SpacingInfo) -> VHSResult`
    *(Supports two standard veterinary inputs via `spine_points`: if `len(spine_points) == 2`, treats `spine_points[0]->spine_points[1]` as a reference span of `n_vertebrae` thoracic bodies (default `1` single T4 body length, or `n_vertebrae` parameter); if `len(spine_points) >= 3`, treats `spine_points` as consecutive cranial vertebral endplate landmarks starting at T4 `[T4, T5, T6, ...]` and interpolates exact fractional vertebral units along the curved thoracic spine exactly like clinical Buchanan VHS!)*

- [ ] **Step 1: Write failing `tests/test_measurements.py`**

```python
def test_anisotropic_and_missing_pixel_spacing():
    # row_mm = 0.2 (Y), col_mm = 0.1 (X) -> delta_x=100 -> 10mm, delta_y=50 -> 10mm -> hypot = sqrt(200)
    aniso = SpacingInfo(row_mm=0.2, col_mm=0.1, source="PixelSpacing", magnification_caveat=None)
    d = measure_distance((10, 20), (110, 70), aniso)
    assert d.distance_mm == pytest.approx(math.hypot(10.0, 10.0))
    assert d.caveat is None

    missing = SpacingInfo(row_mm=None, col_mm=None, source="none", magnification_caveat=None)
    d_none = measure_distance((0, 0), (30, 40), missing)
    assert d_none.distance_px == pytest.approx(50.0)
    assert d_none.distance_mm is None
    assert "spacing" in (d_none.caveat or "").lower()


def test_compute_vhs_curved_vertebral_landmarks():
    spacing = SpacingInfo(row_mm=0.139, col_mm=0.139, source="ImagerPixelSpacing", magnification_caveat="mag")
    # 12 vertebral landmarks spaced 100 px apart along X (T4..T15)
    spine = [(float(i * 100), 200.0) for i in range(13)]
    # Long axis = 560 px (5.6 v), Short axis = 420 px (4.2 v) -> VHS = 9.8 v
    res = compute_vhs(
        long_p1=(500, 300),
        long_p2=(500, 860),
        short_p1=(300, 550),
        short_p2=(720, 550),
        spine_points=spine,
        spacing=spacing,
    )
    assert res.long_axis_v == pytest.approx(5.6, abs=0.02)
    assert res.short_axis_v == pytest.approx(4.2, abs=0.02)
    assert res.vhs == pytest.approx(9.8, abs=0.03)
```

- [ ] **Step 2: Run `uv run pytest tests/test_measurements.py -v` to verify failure**

Run: `uv run pytest tests/test_measurements.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `measurements.py`**

Implement `measure_distance`, `measure_ratio`, and `compute_vhs` (with `n_vertebrae: float = 1.0` when `len(spine_points) == 2`, and piecewise cumulative arc-length interpolation from T4 when `len(spine_points) >= 3`, linearly extrapolating the mean vertebral length if `L` exceeds the last supplied landmark).

- [ ] **Step 4: Run `uv run pytest tests/test_measurements.py -v` to verify pass**

Run: `uv run pytest tests/test_measurements.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/xray_review/models.py src/xray_review/measurements.py tests/test_measurements.py
git commit -m "feat: add calibrated distance, ratio, and Buchanan VHS measurements"
```

---

### Task 4: Publication Annotations & Multi-Panel Comparisons

**Files:**
- Modify: `src/xray_review/models.py`
- Create: `src/xray_review/annotations.py`
- Test: `tests/test_annotations.py`

**Interfaces:**
- Consumes: `LoadedView`, `RenderParams`, `render_view_to_array`, `measure_distance`.
- Produces:
  - `AnnotationSpec(kind: Literal["circle", "ellipse", "box", "arrow", "caliper", "label"], points: list[tuple[float, float]], radius: float | None = None, rx: float | None = None, ry: float | None = None, text: str | None = None, color: str = "#00E5FF", thickness: int = 3)`
    - `circle`: `points=[(cx, cy)]`, `radius=r` (in source DICOM pixels!)
    - `ellipse`: `points=[(cx, cy)]`, `rx`, `ry` (in source pixels)
    - `box`: `points=[(x, y, ...)]` or `[(x1, y1), (x2, y2)]` (top-left & bottom-right in source pixels)
    - `arrow`: `points=[(tail_x, tail_y), (tip_x, tip_y)]` pointing at `(tip_x, tip_y)` with optional `text` pill anchored at `(tail_x, tail_y)`
    - `caliper`: `points=[(x1, y1), (x2, y2)]` drawing line + perpendicular end-caps + midpoint pill (`text` if supplied, else auto-formatted `"14.2 mm*"` / `"102 px"`)
    - `label`: `points=[(x, y)]` + `text`
  - `render_annotated_figure(view: LoadedView, output_path: Path, params: RenderParams, annotations: list[AnnotationSpec], *, scale_bar_mm: float | None = None, title: str | None = None) -> RenderResult` — forces `params.grid = False` so publication crops never carry working grids.
  - `render_side_by_side(panels: list[tuple[Path, str]], output_path: Path) -> Path` — combines 2–4 rendered PNGs horizontally with uniform height and clean top panel captions.

- [ ] **Step 1: Write failing `tests/test_annotations.py`**

```python
def test_circle_and_caliper_map_source_coords_onto_crop(tmp_path):
    img = np.full((300, 400), 20000, dtype=np.uint16)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "a.dcm", img), cache_dir=tmp_path / "cache")
    crop = CropBox(100, 50, 200, 200)
    # Circle centered at source (200, 150) -> center of the 200x200 crop at (100, 100), radius 40
    out = tmp_path / "annotated.png"
    render_annotated_figure(
        view,
        out,
        RenderParams(crop=crop, window_center=20000, window_width=10000, zoom=1.0, grid=True),
        annotations=[
            AnnotationSpec(kind="circle", points=[(200, 150)], radius=40, color="#FF3366", text="Nodule?"),
            AnnotationSpec(kind="caliper", points=[(140, 180), (260, 180)], color="#00E5FF"),
        ],
        scale_bar_mm=10.0,
    )
    arr = np.asarray(Image.open(out).convert("RGB"))
    # Grid was forced off -> exact crop dimensions 200x200
    assert arr.shape == (200, 200, 3)
    # Top of circle at crop (x=100, y=150-50-40=60) has strong red channel from #FF3366 stroke
    assert arr[60, 100, 0] > 180 and arr[60, 100, 0] > arr[60, 100, 1] + 50


def test_annotation_partially_outside_crop_clips_cleanly(tmp_path):
    img = np.full((200, 200), 25000, dtype=np.uint16)
    view = load_dicom_view(make_synthetic_dcm(tmp_path / "clip.dcm", img), cache_dir=tmp_path / "cache")
    out = tmp_path / "edge.png"
    render_annotated_figure(
        view,
        out,
        RenderParams(crop=CropBox(50, 50, 100, 100)),
        annotations=[
            AnnotationSpec(kind="circle", points=[(55, 55)], radius=30, text="Edge finding"),
            AnnotationSpec(kind="arrow", points=[(10, 10), (70, 70)], text="From outside"),
        ],
    )
    assert out.exists()
    assert Image.open(out).size == (100, 100)


def test_side_by_side_panel_builder(tmp_path):
    p1, p2 = tmp_path / "p1.png", tmp_path / "p2.png"
    Image.new("RGB", (200, 150), (30, 30, 30)).save(p1)
    Image.new("RGB", (300, 300), (80, 80, 80)).save(p2)
    out = render_side_by_side([(p1, "Standard"), (p2, "CLAHE + Bone")], tmp_path / "combo.png")
    w, h = Image.open(out).size
    assert w > 400 and h >= 300
```

- [ ] **Step 2: Run `uv run pytest tests/test_annotations.py -v` to verify failure**

Run: `uv run pytest tests/test_annotations.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `annotations.py`**

Use `Pillow` (`ImageDraw` at `2x` supersampling downsampled with `Image.Resampling.LANCZOS` for crisp anti-aliased circles, arrows, calipers, and pill-backed text labels!) mapping source `(sx, sy)` to crop canvas `((sx - crop.x) * scale_x, (sy - crop.y) * scale_y)`, clamping text pill boxes inside `[4..canvas_w-4, 4..canvas_h-4]` so labels near borders remain readable inside the frame. Draw optional `scale_bar_mm` in bottom-right corner (`bar_px = (scale_bar_mm / col_mm) * scale_x`, labeled `"10 mm*"` when `ImagerPixelSpacing`).

- [ ] **Step 4: Run `uv run pytest tests/test_annotations.py -v` to verify pass**

Run: `uv run pytest tests/test_annotations.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```powershell
git add src/xray_review/models.py src/xray_review/annotations.py tests/test_annotations.py
git commit -m "feat: add anti-aliased source-coord annotations and side-by-side panels"
```

---

### Task 5: Self-Contained HTML Report Compiler

**Files:**
- Create: `src/xray_review/reporting.py`
- Test: `tests/test_reporting.py`

**Interfaces:**
- Consumes: `report.md` on disk, relative local PNG figures, optional `list[ViewMetadata]`.
- Produces:
  - `build_html_report(markdown_path: Path, output_html_path: Path | None = None, *, views_meta: list[ViewMetadata] | None = None, title: str | None = None) -> Path`

- [ ] **Step 1: Write failing `tests/test_reporting.py`**

```python
def test_build_html_report_embeds_base64_and_disclaimer(tmp_path):
    figs = tmp_path / "figures"
    figs.mkdir()
    Image.new("RGB", (80, 60), (12, 180, 220)).save(figs / "thorax.png")
    md = tmp_path / "report.md"
    md.write_text("# Radiology Review — Tootsie Boos\n\n![Thorax crop](figures/thorax.png)\n", encoding="utf-8")

    html_path = build_html_report(md)
    html = html_path.read_text(encoding="utf-8")
    assert html_path == tmp_path / "report.html"
    assert "data:image/png;base64," in html
    assert "figures/thorax.png" not in html
    assert "veterinary" in html.lower() and "disclaimer" in html.lower()


def test_report_normalizes_backslash_paths_and_errors_on_missing_figure(tmp_path):
    figs = tmp_path / "figures"
    figs.mkdir()
    Image.new("RGB", (40, 40), (100, 100, 100)).save(figs / "heart.png")
    md_win = tmp_path / "win.md"
    md_win.write_text("![Heart](figures\\heart.png)\n", encoding="utf-8")
    html = build_html_report(md_win).read_text(encoding="utf-8")
    assert "data:image/png;base64," in html

    md_bad = tmp_path / "bad.md"
    md_bad.write_text("![Missing](figures/nope.png)\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="nope.png"):
        build_html_report(md_bad)
```

- [ ] **Step 2: Run `uv run pytest tests/test_reporting.py -v` to verify failure**

Run: `uv run pytest tests/test_reporting.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `reporting.py`**

Convert Markdown (`tables`, `fenced_code`, `attr_list` extensions) via `markdown.markdown`, rewrite every `<img ... src="...">` where `src` is not `http(s):` or `data:`: normalize `\` -> `/`, resolve relative to `markdown_path.parent`, verify existence (`raise FileNotFoundError(f"Referenced figure not found: {src_norm} (resolved to {img_path})")`), and inline `data:image/<mime>;base64,...`. Render via `jinja2.Template` with clean clinical print typography (`@media print` page-break-inside avoid on figures), optional signalment summary header when `views_meta` is supplied, and a prominent non-diagnostic veterinary review disclaimer banner.

- [ ] **Step 4: Run `uv run pytest tests/test_reporting.py -v` to verify pass**

Run: `uv run pytest tests/test_reporting.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```powershell
git add src/xray_review/reporting.py tests/test_reporting.py
git commit -m "feat: add self-contained base64 HTML radiology report compiler"
```

---

### Task 6: CLI (`xray`), Radiology Skill (`SKILL.md`), `AGENTS.md` & Tootsie Smoke Test

**Files:**
- Create: `src/xray_review/cli.py`
- Create: `.agents/skills/xray-review/SKILL.md`
- Create: `AGENTS.md`
- Test: `tests/test_cli_and_smoke.py`

**Interfaces:**
- Consumes: `dicom_io`, `rendering`, `measurements`, `annotations`, `reporting`.
- Produces CLI (`uv run xray ...`) returning parseable JSON to stdout on every command:
  - `uv run xray inspect <study_or_dcm_path> [--out-dir <dir>] [--chart <path>] [--no-survey]`
    Outputs JSON containing `patient`, `views` (each with `view_id`, `dcm_path`, dimensions, `spacing`, `intensity_percentiles`, `survey_png`), and `discovered_charts`. Unless `--no-survey`, renders full-study gridded survey PNGs into `<out_dir>/survey/`.
  - `uv run xray render <dcm_path> --out <png_path> [--crop x,y,w,h] [--wc <float> --ww <float>] [--pmin <float> --pmax <float>] [--preset survey|bone|lung|soft_tissue|abdomen] [--clahe <float>] [--gamma <float>] [--invert] [--colormap none|bone|inferno|viridis|turbo] [--zoom <float>] [--grid / --no-grid] [--grid-step <int>]`
    Outputs JSON `RenderResult` + `roi_stats`. (Default `--grid` is `True` for working renders!)
  - `uv run xray measure <dcm_path> [--p1 x,y --p2 x,y] [--den-p1 x,y --den-p2 x,y --label <str>] [--vhs-long x1,y1,x2,y2 --vhs-short x1,y1,x2,y2 --vhs-spine x1,y1;x2,y2;...]`
    Outputs JSON `DistanceResult`, `RatioResult`, and/or `VHSResult`.
  - `uv run xray annotate <dcm_path> --out <png_path> [--crop x,y,w,h] [same window/preset/clahe/invert flags] [--circle cx,cy,r[:label[:color]]] [--ellipse cx,cy,rx,ry[:label[:color]]] [--box x1,y1,x2,y2[:label[:color]]] [--arrow tail_x,tail_y,tip_x,tip_y[:label[:color]]] [--caliper x1,y1,x2,y2[:label[:color]]] [--label x,y,text[:color]] [--spec-json <json_str_or_file>] [--scale-bar-mm <float>] [--side-by-side panel1.png::Caption1,panel2.png::Caption2]`
    Outputs JSON with final clean `output_path` (`grid` forced off) and `source_crop`.
  - `uv run xray report <report_md_path> [--out <html_path>] [--study <study_dir>]`
    Outputs JSON `{"markdown_path": ..., "html_path": ...}`.

- [ ] **Step 1: Write failing `tests/test_cli_and_smoke.py`**

```python
TOOTSIE_DIR = Path(__file__).resolve().parents[1] / "xrays" / "Tootsie_Boos" / "20261205"


def test_cli_end_to_end_synthetic(tmp_path):
    study = tmp_path / "study"
    arr = np.linspace(16000, 48000, 200 * 250, dtype=np.uint16).reshape(200, 250)
    dcm = make_synthetic_dcm(study / "lat.dcm", arr)

    r_ins = runner.invoke(app, ["inspect", str(study), "--out-dir", str(tmp_path / "session")])
    assert r_ins.exit_code == 0, r_ins.output
    ins_data = json.loads(r_ins.stdout)
    assert Path(ins_data["views"][0]["survey_png"]).exists()

    crop_png = tmp_path / "session" / "crop.png"
    r_ren = runner.invoke(app, ["render", str(dcm), "--out", str(crop_png), "--crop", "20,20,120,100", "--preset", "lung", "--clahe", "2.0"])
    assert r_ren.exit_code == 0, r_ren.output
    assert crop_png.exists()

    r_meas = runner.invoke(app, ["measure", str(dcm), "--p1", "10,10", "--p2", "110,10"])
    assert r_meas.exit_code == 0
    assert json.loads(r_meas.stdout)["distance"]["distance_mm"] == pytest.approx(13.9, abs=0.1)

    fig_png = tmp_path / "report" / "figures" / "f1.png"
    r_ann = runner.invoke(app, ["annotate", str(dcm), "--out", str(fig_png), "--crop", "10,10,150,150", "--circle", "80,80,25:Target:#00E5FF", "--scale-bar-mm", "5"])
    assert r_ann.exit_code == 0, r_ann.output
    assert fig_png.exists()

    md_path = tmp_path / "report" / "report.md"
    md_path.write_text("# Test Report\n\n![Finding](figures/f1.png)\n", encoding="utf-8")
    r_rep = runner.invoke(app, ["report", str(md_path), "--study", str(study)])
    assert r_rep.exit_code == 0, r_rep.output
    assert Path(json.loads(r_rep.stdout)["html_path"]).exists()


@pytest.mark.skipif(not TOOTSIE_DIR.exists(), reason="Tootsie DICOM study not present")
def test_tootsie_study_readonly_smoke(tmp_path):
    dcms = sorted(TOOTSIE_DIR.glob("*.dcm"))
    assert len(dcms) == 3
    hashes_before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in dcms}

    r = runner.invoke(app, ["inspect", str(TOOTSIE_DIR), "--out-dir", str(tmp_path / "smoke"), "--cache-dir", str(tmp_path / "cache")])
    assert r.exit_code == 0, r.output
    payload = json.loads(r.stdout)
    assert len(payload["views"]) == 3
    for v in payload["views"]:
        assert v["width"] == 2885 and v["height"] == 2374
        assert Path(v["survey_png"]).exists()

    hashes_after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in dcms}
    assert hashes_before == hashes_after
```

- [ ] **Step 2: Run `uv run pytest tests/test_cli_and_smoke.py -v` to verify failure**

Run: `uv run pytest tests/test_cli_and_smoke.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'xray_review.cli'`).

- [ ] **Step 3: Implement `cli.py`, `.agents/skills/xray-review/SKILL.md`, and `AGENTS.md`**

Implement `src/xray_review/cli.py` with `--cache-dir` defaulting to `.xray_cache` across commands.
Write `.agents/skills/xray-review/SKILL.md` and `AGENTS.md` covering:
- Exact CLI reference (`uv run xray inspect|render|measure|annotate|report`).
- Unified source-pixel coordinate rule (read `(x, y)` directly off gridded working renders; pass the exact same `(x, y)` to `render --crop`, `measure`, and `annotate`).
- **4-Pass Veterinary Radiology Protocol:**
  - **Intake:** `uv run xray inspect <study_dir> --out-dir sessions/<run>` -> record signalment, spacing/magnification caveat, and discovered chart paths (do **not** open narrative chart files yet unless user explicitly asked a narrow chart question first).
  - **Pass 1 (Global Survey):** View all gridded survey PNGs via `read_file`; note positioning, exposure, artifacts, symmetry, and regions of interest.
  - **Pass 2 (Systematic Regional Deep-Dives):** Iterate with `uv run xray render` + `read_file` across:
    1. *Thorax & Airways* (`--preset lung`, `--clahe 2.0`, plus `--invert` check for subtle nodules/interstitial patterns/tracheal luminal diameter).
    2. *Cardiovascular* (`LAT_RIGHT` & `LAT_LEFT` + `VD`; compute Buchanan VHS via `uv run xray measure --vhs-long ... --vhs-short ... --vhs-spine ...` after verifying landmark coordinates on a zoomed cardiac/thoracic-spine gridded crop).
    3. *Musculoskeletal & Spine* (`--preset bone`, `--clahe 1.5`: cervical/thoracic/lumbar/sacral spine, disc spaces, spondylosis, ribs, shoulders/hips/stifles included in FOV).
    4. *Abdomen, GI & Urogenital* (`--preset abdomen` / `soft_tissue`, `--clahe 2.0`: diaphragm/liver/stomach axis, spleen, kidneys, small/large bowel gas/foreign-body/fecal patterns, urinary bladder/mineralization).
  - **Pass 3 (Clinical Chart Correlation & Re-Check):** Read any discovered/supplied chart files via `read_file`, map clinical signs/labs against Pass 1–2 observations, run targeted high-zoom renders on any chart-implicated organ systems, and resolve discrepancies across orthogonal views (`LAT_RIGHT` vs `LAT_LEFT` vs `VD`).
  - **Pass 4 (Verified Annotations & Report Compilation):** For every key finding (and normal reference landmarks like VHS), run `uv run xray annotate` into `reports/<Patient>/<Date>/figures/`, **visually inspect every generated figure PNG with `read_file` to confirm circles/arrows/calipers land accurately** (re-adjusting coordinates if off by even a small margin!), write `reports/<Patient>/<Date>/report.md` following the spec's 6-section structure, and compile `report.html` via `uv run xray report`.

- [ ] **Step 4: Run full test suite (`uv run pytest -v`) and CLI `--help` check**

Run: `uv run pytest -v && uv run xray --help`
Expected: All tests in `tests/` PASS (including `test_tootsie_study_readonly_smoke`) and `xray --help` lists `inspect`, `render`, `measure`, `annotate`, `report`.

- [ ] **Step 5: Commit**

```powershell
git add src/xray_review/cli.py .agents/skills/xray-review/SKILL.md AGENTS.md tests/test_cli_and_smoke.py
git commit -m "feat: add xray CLI, iterative radiology review skill, and Tootsie smoke test"
```
