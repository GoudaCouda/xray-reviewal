---
name: xray-review
description: Conduct an iterative, radiologist-style 4-pass review of veterinary DICOM studies using 16-bit re-rendering, calibrated measurements, multimodal chart correlation, visually verified annotations, and self-contained HTML reporting.
---

# Veterinary X-Ray Reviewal Workflow

Use this skill whenever asked to review DICOM radiographs (`xrays/.../*.dcm`) and produce a clinical-style radiology report with annotated reference figures.

## Non-Negotiable Rules

1. **Never modify source `.dcm` files.** All inspection, caching, rendering, and annotation is strictly read-only on `xrays/`.
2. **Never re-window an exported 8-bit PNG.** Always run `uv run xray render` or `uv run xray annotate` against the `.dcm` path so every contrast/zoom tweak originates from the raw cached pixel array.
3. **Unified Source-Pixel Coordinates:** Every `--crop`, `measure`, `cite`, and `annotate` coordinate `(x, y)` is in **full-resolution source DICOM pixels** (`0..width`, `0..height`, top-left origin). Read `(x, y)` directly off gridded working PNGs—even on zoomed crops, the border rulers show global source `(x, y)` coordinates.
4. **Use Contrast & Symmetry Telemetry:** Check `roi_stats` (`bits_stored`, `window_low`, `window_high`, `clipped_black_pct`, `clipped_white_pct`, `percentiles`) returned by `render` / `sweep` / `tile` to spot saturated white/black zones and pick targeted intensity bands (`--pmin`/`--pmax` or `--wc`/`--ww`). On `compare-roi`, interpret `diff_pct_of_range` and `effect_size` alongside patient rotation and anatomy.
5. **Visual Verification Gate for Annotations:** Inspect every generated publication figure via `read_file` to confirm circles, arrows, calipers, and labels land accurately on the intended anatomy before compiling `report.html`.
6. **Magnification Caveat:** When `spacing.source == "ImagerPixelSpacing"`, state that millimeter sizes are detector-plane estimates subject to radiographic magnification, and pair them with magnification-invariant ratios where applicable.

## CLI Quick Reference

- `uv run xray inspect <study_or_dcm> --out-dir sessions/<run> [--chart <path>]`
- `uv run xray render <dcm> --out <png> [--crop x,y,w,h] [--preset survey|lung|soft_tissue|abdomen|mediastinum|bone] [--wc <f> --ww <f>] [--pmin <f> --pmax <f>] [--clahe 0.0] [--gamma 1.0] [--invert] [--colormap none|bone|inferno|viridis|turbo] [--zoom 2.0] [--grid/--no-grid]`
- `uv run xray sweep <dcm> --out <png> [--crop x,y,w,h] [--clahe 0.0] [--zoom 1.0] [--grid/--no-grid]` *(2x2 soft-tissue / lung / bone / inverted contact sheet)*
- `uv run xray tile <dcm> --out-dir <dir> [--rows 2 --cols 2 --overlap 0.15 --preset mediastinum]` *(overlapping foreground grid tiles)*
- `uv run xray compare-roi <dcm> --box1 x,y,w,h --box2 x,y,w,h [--label1 right --label2 left --preview <png>]` *(16-bit density symmetry check)*
- `uv run xray measure <dcm> [--p1 x,y --p2 x,y] [--den-p1 x,y --den-p2 x,y --label <str>] [--vhs-long x1,y1,x2,y2 --vhs-short x1,y1,x2,y2 --vhs-spine x1,y1;x2,y2;...] [--preview <png>]`
- `uv run xray cite <dcm> --out reports/<Patient>/<Date>/figures/<fig>.png --circle cx,cy,r:Label:#FF3366 [--id C1] [--preset soft_tissue] [--pad 3.5] [--inset/--no-inset] [--scale-bar-mm 10]` *(auto-cropped overview locator + zoomed detail)*
- `uv run xray annotate <dcm> --out reports/<Patient>/<Date>/figures/<fig>.png [--crop x,y,w,h] [--preset ...] [--clahe ...] [--circle cx,cy,r:Label:#00E5FF] [--arrow tx,ty,tipx,tipy:Label:#FF3366] [--caliper x1,y1,x2,y2::#FFD166] [--scale-bar-mm 10]`
- `uv run xray annotate --panel "a.png::Standard" --panel "b.png::CLAHE + Inverted" --out <combo.png>`
- `uv run xray report reports/<Patient>/<Date>/report.md --study <study_dir>`
- `uv run xray review <study_dir> --model gpt-4o [--base-url <url>] [--api-key <key>] [--reasoning-effort medium]` *(standalone uncapped OpenAI / OpenAI-compatible API runner)*

## 4-Pass Iterative Radiology Protocol

### Intake
1. Run `uv run xray inspect <study_dir> --out-dir sessions/<patient>_<date>`.
2. Record signalment (species, age/DOB, sex, weight), technique (`kVp`, view labels), `spacing` source/caveat, and any `discovered_charts`.
3. **Do not read narrative chart notes yet** (unless the user explicitly asked a narrow chart-driven question first)—perform the blind radiographic sweep first to avoid anchoring bias.

### Pass 1: Global Survey
1. Read all generated `survey/*.png` files via `read_file`.
2. Assess positioning/rotation, collimation, exposure, skin-fold/superimposition artifacts, and note rough `(x, y)` bounding boxes for each anatomical region across all views (`LAT_RIGHT`, `VD`, `LAT_LEFT`).

### Pass 2: Systematic Regional Deep-Dives
For each region below, iteratively run `uv run xray render` (keeping `--grid` enabled!) and inspect via `read_file`, adjusting crop, window/preset, `--clahe`, `--invert`, and `--zoom` until every structure is clearly evaluated:
1. **Thorax & Airways:** `--preset lung --clahe 2.0` and a companion `--invert` pass to catch subtle pulmonary nodules, interstitial/bronchial patterns, pleural effusion/fissure lines, and tracheal lumen diameter.
2. **Cardiovascular:** Compare `LAT_RIGHT`, `LAT_LEFT`, and `VD`. Zoom into heart + cranial thoracic spine (`T4` onward) with `--preset soft_tissue` and `--preset bone`, read exact landmark coordinates from the grid, and compute Buchanan VHS via `uv run xray measure --vhs-long ... --vhs-short ... --vhs-spine ...`.
3. **Musculoskeletal & Spine:** `--preset bone --clahe 1.5` along cervical/thoracic/lumbar/sacral spine, intervertebral disc spaces, spondylosis, sternebrae, ribs, and included appendicular joints.
4. **Abdomen, GI & Urogenital:** `--preset abdomen --clahe 2.0` (and `--invert` if looking for faint calculi/mineralization): hepatic silhouette/gastric axis, spleen, kidneys, small/large bowel gas/fecal/foreign-body patterns, urinary bladder, and retroperitoneal detail.

### Pass 3: Clinical Chart Correlation & Targeted Re-Check
1. Read any discovered or user-supplied chart files (`.md`, `.txt`, `.pdf`, `.json`, lab/chart images) via `read_file`.
2. Correlate clinical signs, physical exam findings, and lab results against Pass 1–2 radiographic observations.
3. Run high-zoom re-checks on any chart-implicated regions and cross-check suspected findings across orthogonal views (`LAT_RIGHT` vs `LAT_LEFT` vs `VD`) to separate true lesions from superimposition.

### Pass 4: Verified Annotations & Report Synthesis
1. Render clean publication figures (`reports/<Patient>/<Date>/figures/*.png`) using `uv run xray annotate` (grids are automatically stripped; add `--scale-bar-mm` and side-by-side panels where helpful).
2. Inspect **every** generated figure via `read_file` to verify annotation placement and readability.
3. Author `reports/<Patient>/<Date>/report.md` with:
   - Patient Signalment & Clinical Context (noting whether chart data was provided)
   - Study & Technique Summary
   - Systematic Findings by Anatomical System (with inline `![Caption](figures/...)`, measurements, and multi-view cross-references)
   - Prioritized Radiographic Impressions / Differentials
   - Recommended Follow-Up & Questions for the Veterinarian
   - Veterinary Non-Diagnostic Review Disclaimer
4. Compile `report.html` via `uv run xray report reports/<Patient>/<Date>/report.md --study <study_dir>`.
