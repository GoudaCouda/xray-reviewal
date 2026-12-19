# X-Ray Reviewal Harness

An iterative **16-bit DICOM multimodal vision-agent toolkit**, reusable **Agent Skill**, and **blind evaluation suite** for projection radiographs (veterinary & human).

Standard vision-language workflows compress medical radiographs into single-pass 8-bit PNGs, discarding subtle lung, mediastinal, and bone contrast. **X-Ray Reviewal Harness** gives vision agents direct, read-only access to high-bit-depth DICOM masters with live contrast/clipping telemetry, unified source-pixel coordinates, parallel blind dual-reader verification, and visually cited HTML reporting.

---

## Architecture

```mermaid
flowchart LR
    DCM["16-bit DICOM Study (Read-Only)"] --> IO["DICOM Loader & Raw Cache"]
    IO --> TOOLS["Agent CLI / Tool Layer<br/>inspect · render · sweep · tile<br/>compare-roi · measure · cite · annotate"]
    TOOLS --> TELEM["Contrast & Clipping Telemetry<br/>(roi_stats, percentiles, effect_size)"]
    TELEM --> AGENT["Multimodal Vision Agent<br/>(OpenAI-Compatible API or Agent Skill)"]
    AGENT -->|Re-window / Zoom / Measure| TOOLS
    AGENT --> DUAL["Parallel Blind Dual-Reader<br/>+ Neutral Inconsistency Follow-Up"]
    DUAL --> REPORT["Visually Cited HTML Report"]
```

---

## Key Capabilities

- **Lossless 16-Bit Source Rendering:** Source `.dcm` files remain strictly read-only. Every crop, window/level preset (`lung`, `mediastinum`, custom `wc`/`ww` or percentile bounds), measurement, and annotation is computed fresh from the raw pixel array.
- **Unified Source-Pixel Coordinate System:** Every working render includes border rulers in global source DICOM pixel coordinates (`0..width`, `0..height`), eliminating offset math when agents zoom into regions of interest.
- **Real-Time Contrast & Clipping Telemetry:** `render`, `sweep`, and `tile` return `roi_stats` (`bits_stored`, `window_low`, `window_high`, `clipped_black_pct`, `clipped_white_pct`, `p1..p99`) so agents can detect saturated zones and adapt windowing dynamically.
- **Objective ROI Density Comparison:** `compare-roi` compares raw 16-bit pixel distributions between two regions and outputs normalized range differences (`diff_pct_of_range`) and pooled `effect_size`.
- **Parallel Blind Dual-Reader Verification:** The standalone multimodal API runner supports independent parallel blind readers (`--dual-read`) with a neutral inconsistency follow-up pass to mitigate single-pass diagnostic bias.
- **Blind Benchmark Evaluation (`VetXRay` & `LIDC-IDRI`):** `benchmarks/sample_eval_batch.py` constructs balanced, randomized blinded case directories (`Case_01..Case_N`) alongside an isolated ground-truth dossier (radiologist tags, pathology, CT-verified nodule measurements) hidden from reviewers.
- **Reusable Agent Skill:** Bundled under `.agents/skills/xray-review/SKILL.md` for direct drop-in use inside coding/vision agent harnesses.

---

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync

# Run unit tests
uv run pytest -v
```

### CLI Workflow

```bash
# 1. Inspect a DICOM study and generate overview working renders
uv run xray inspect xrays/<study_dir> --out-dir sessions/<run>

# 2. Render a zoomed crop with a window preset and ROI telemetry
uv run xray render <file.dcm> --out crop.png --crop x,y,w,h --preset lung

# 3. Generate a 2x2 multi-window contact sheet or overlapping foreground tiles
uv run xray sweep <file.dcm> --out sweep.png --crop x,y,w,h
uv run xray tile <file.dcm> --out-dir tiles/ --rows 2 --cols 2 --preset mediastinum

# 4. Objective 16-bit density symmetry check and anatomical measurement
uv run xray compare-roi <file.dcm> --box1 x,y,w,h --box2 x,y,w,h --preview roi.png
uv run xray measure <file.dcm> --p1 x1,y1 --p2 x2,y2 --preview measure.png

# 5. Generate auto-framed citation figures (locator + zoom) and compile HTML report
uv run xray cite <file.dcm> --out fig1.png --circle cx,cy,r:Finding:#FF3366 --id C1 --scale-bar-mm 10
uv run xray report reports/<run>/report.md --study xrays/<study_dir>
```

### Standalone Multimodal API Runner

```bash
# Run an independent multimodal agent review (OpenAI or OpenAI-compatible endpoint)
uv run xray review xrays/<study_dir> --model gpt-4o [--dual-read] [--base-url <url>]
```

---

## Repository Layout

```text
src/xray_review/
├── agent_runner.py   # Multimodal API agent loop & parallel blind dual-reader
├── annotations.py    # Auto-cropped locator citations, overlays & side-by-side figures
├── cli.py            # Typer CLI (inspect, render, sweep, tile, compare-roi, measure, cite, annotate, report, review)
├── dicom_io.py       # Read-only DICOM study discovery & cached raw pixel loading
├── measurements.py   # Pixel/mm distance, VHS ratios & 16-bit ROI density stats
├── rendering.py      # Multi-window rendering, foreground tiling & contrast telemetry
└── reporting.py      # Jinja2 Markdown-to-HTML clinical review report compiler
benchmarks/
└── sample_eval_batch.py  # Blinded VetXRay & LIDC-IDRI benchmark batch generator
tests/                    # Pytest test suite
```

---

## Privacy & Disclaimer

- `xrays/`, `reports/`, `sessions/`, and `.xray_cache/` are git-ignored so patient studies are never committed.
- This project is a research and evaluation harness for multimodal vision agents — **not** a certified clinical medical device.
