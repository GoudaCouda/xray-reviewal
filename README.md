# X-Ray Vision Agent & Evaluation Harness

An AI agent toolkit that lets vision models **actively inspect and manipulate raw medical X-rays** instead of looking at a single static screenshot.

When you feed a vision model a normal compressed PNG of a radiograph, it can't zoom in cleanly or adjust brightness/contrast to see through dense tissue vs. air-filled lungs. This toolkit gives multimodal models CLI tools to work with raw 16-bit DICOM files directly—zooming into regions, shifting contrast windows, taking measurements, and running blind second-opinion checks.

## What It Does

- **Active image manipulation for vision models:** Models can zoom into regions, sweep across contrast/brightness presets (`lung`, `mediastinum`, or custom windows), and tile images on demand while keeping the original `.dcm` files read-only.
- **Coordinate-accurate measurements & annotations:** Working renders include border rulers in original image coordinates so the model can measure structures, compare left/right density, and place citation circles without coordinate drift.
- **Blind second-opinion reviews (`--dual-read`):** The standalone API runner can run two independent blind model passes on the same study and automatically flag where their interpretations disagree.
- **Radiology benchmark sampler:** Includes a script (`benchmarks/sample_eval_batch.py`) that builds randomized, blinded evaluation batches from public datasets (**VetXRay** and **LIDC-IDRI**) while keeping ground-truth labels isolated from the reviewer.
- **Cited HTML reports:** Compiles findings and zoomed locator figures into a readable HTML report.

## Quick Start

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -v
```

### Example Commands

```bash
# Inspect a DICOM study and create overview renders
uv run xray inspect xrays/<study_dir> --out-dir sessions/<run>

# Zoom into a region with a specific contrast preset
uv run xray render <file.dcm> --out crop.png --crop x,y,w,h --preset lung

# Generate a 2x2 contrast sweep or overlapping tiles
uv run xray sweep <file.dcm> --out sweep.png --crop x,y,w,h
uv run xray tile <file.dcm> --out-dir tiles/ --rows 2 --cols 2 --preset mediastinum

# Measure distance or compare density between two regions
uv run xray measure <file.dcm> --p1 x1,y1 --p2 x2,y2 --preview measure.png
uv run xray compare-roi <file.dcm> --box1 x,y,w,h --box2 x,y,w,h --preview roi.png

# Run a standalone multimodal API review (supports OpenAI-compatible endpoints)
uv run xray review xrays/<study_dir> --model gpt-4o --dual-read
```

## Layout

- `src/xray_review/agent_runner.py` — Multimodal API loop and blind dual-reader mode
- `src/xray_review/cli.py` — CLI entrypoints (`inspect`, `render`, `sweep`, `tile`, `compare-roi`, `measure`, `cite`, `annotate`, `report`, `review`)
- `src/xray_review/rendering.py` & `dicom_io.py` — Read-only DICOM loading, windowing, tiling, and contrast stats
- `src/xray_review/measurements.py` & `annotations.py` — Pixel/mm measurements, ROI comparisons, and locator figures
- `benchmarks/sample_eval_batch.py` — Blinded VetXRay / LIDC-IDRI batch sampler
- `tests/` — Pytest test suite

## Note

`xrays/`, `reports/`, `sessions/`, and `.xray_cache/` are git-ignored so patient data is never committed. This is an experimental AI tooling and evaluation project, not a medical device.
