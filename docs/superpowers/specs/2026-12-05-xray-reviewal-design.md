# Iterative Veterinary X-Ray Reviewal System — Design Specification

**Date:** 2026-12-05
**Status:** Draft (Pending User Approval)
**Target Repository:** `C:\Users\austi\projects\xray-reviewal`

---

## 1. Intent & Why

This project sets up an iterative, agent-driven veterinary radiology review workflow in this repository—initially for **Tootsie Boos's** whole-body radiograph study (`xrays/Tootsie_Boos/20261205/*.dcm`) and reusable for any future studies.

An AI agent acting as an iterative radiology reviewer needs to:
1. Inspect DICOM metadata, view orientations, and calibrated detector/pixel spacing.
2. Repeatedly render lossless 8-bit PNG views directly from the original 16-bit DICOM pixel data—adjusting window/contrast, zooming/cropping into specific anatomical regions, applying CLAHE local contrast enhancement, gamma, inversion ("bone-black"), or optional false-color colormaps—and feed those renders back to itself to discover subtle findings.
3. Measure anatomical structures in pixels, detector-plane millimeters, and magnification-invariant anatomical ratios (e.g., Vertebral Heart Score).
4. Optionally correlate findings with clinical chart data (vet notes, bloodwork, history).
5. Produce a structured radiologist-style report backed by clean, cropped, circled, arrowed, and labeled reference images so the user (and their veterinarian) can immediately see every finding discussed.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Read-only 16-bit DICOM decoding:** Decode `DX`/`CR` projection radiographs, including Lossless JPEG 2000 (`1.2.840.10008.1.2.4.90`) 16-bit `MONOCHROME1`/`MONOCHROME2` files, while keeping all source `.dcm` files strictly read-only.
- **Fast `uv`-managed CLI (`uv run xray ...`)** backed by a local 16-bit pixel cache (`.xray_cache/`) with five core subcommands:
  - `inspect`: Read patient/study metadata, view labels, detector/pixel spacing, raw 16-bit intensity histograms/percentiles, and generate initial full-frame survey PNGs with coordinate grids.
  - `render`: Re-render lossless 8-bit PNGs directly from cached 16-bit pixel arrays on every tweak—supporting crop/zoom, explicit window center/width (`WC`/`WW`), ROI-percentile auto-windowing, domain presets (`bone`, `lung`, `soft_tissue`, `abdomen`), CLAHE local contrast enhancement, gamma adjustment, grayscale inversion ("bone-black"), optional colormaps, toggleable coordinate grids, and JSON ROI intensity statistics.
  - `measure`: Compute point-to-point distances in pixels and detector-plane millimeters (`PixelSpacing` with fallback to `ImagerPixelSpacing`, always accompanied by a radiographic magnification caveat), plus magnification-invariant anatomical ratio helpers including **Vertebral Heart Score (VHS)** (cardiac long + short axes transposed onto thoracic vertebrae starting at T4).
  - `annotate`: Render clean publication figures (no working coordinate grid, optional mm scale bar) from 16-bit source crops and window settings, overlaid with circles, ellipses, bounding boxes, arrows, caliper lines, text callouts, and multi-panel side-by-side comparisons (e.g., standard vs. inverted/CLAHE, or `LAT_RIGHT` vs. `LAT_LEFT`).
  - `report`: Assemble the agent's Markdown radiology report (`report.md`) and `figures/*.png` into a single self-contained, print-friendly `report.html` (with base64-embedded images for easy sharing or printing for vet consultations).
- **Codified Agent Workflow:** Provide a repository skill (`.agents/skills/xray-review/SKILL.md`) and `AGENTS.md` defining the systematic iterative review loop, chart correlation protocol, and visual verification requirements for annotations.

### Non-Goals
- Training or bundling custom ML diagnostic models.
- 3D CT/MRI volumetric reconstruction or MPR slicing.
- PACS/DICOMweb network servers.
- Standalone LLM API loops requiring external API keys or separate billing.

### Anti-Goals
- **Never** modify, overwrite, or resave `.dcm` files under `xrays/`.
- **Never** apply contrast/window tweaks on top of previously exported 8-bit PNGs—every render must originate from the cached 16-bit array.
- **Never** include an unverified annotation in the final report: the agent must read coordinates from a gridded render and visually inspect the generated annotated PNG via `read_file` to confirm accurate placement before keeping it.
- **Never** anchor prematurely on clinical chart symptoms at the expense of a complete systematic survey across all views.
- **Never** present `ImagerPixelSpacing` millimeter measurements as exact true-anatomy sizes without noting detector-plane magnification or pairing with anatomical ratios.

---

## 3. Constraints & Existing Study Facts

- **Environment:** Windows, PowerShell (`pwsh`), Python `3.13.7`, `uv 0.7.13`.
- **Existing Study (`xrays/Tootsie_Boos/20261205/`):**
  - 3 DICOM files:
    - `1.2.840.1136982026120501095198719.11.dcm` — `U_WHOLE_BODY_LAT_RIGHT` (`Lat Right`)
    - `1.2.840.1136982026120501101758218.13.dcm` — `U_WHOLE_BODY_VD`
    - `1.2.840.1136982026120501104552458.15.dcm` — `U_WHOLE_BODY_LAT_LEFT`
  - Image geometry & encoding: `2885x2374` (`Cols x Rows`), unsigned 16-bit (`BitsAllocated=16`, `BitsStored=16`, `HighBit=15`, `PixelRepresentation=0`), `MONOCHROME2`, Lossless JPEG 2000 (`1.2.840.10008.1.2.4.90`).
  - Calibration & windowing: `ImagerPixelSpacing = 0.139\0.139` mm (`PixelSpacing` absent); header `WindowCenter = 32768`, `WindowWidth = 32768` (generic full-range default), with dark collimator borders and bright lead markers that make ROI-percentile auto-windowing essential.
  - Signalment & acquisition: Patient `Boos^Tootsie` (`UVC_137076`), Canine, Spayed Female (`F`, `ALTERED`), DOB `2010-06-13`, Weight `14.881` kg, `80` kVp, `Sound SmartDR` / `HousePaws Mobile Veterinary Service`.
- **Dependencies (`pyproject.toml` via `uv`):**
  - `pydicom`
  - `pylibjpeg` + `pylibjpeg-openjpeg` (or `pillow` OpenJPEG/JPEG 2000 support verified against `1.2.840.10008.1.2.4.90`)
  - `numpy`
  - `opencv-python-headless` (or `scikit-image`/`scipy` + `Pillow` for CLAHE, resizing, and crisp anti-aliased vector-style annotations)
  - `markdown` and `jinja2` (for compiling `report.md` + `figures/*.png` into self-contained `report.html`)

---

## 4. Approaches Considered

1. **Python Radiology CLI + Repo Skill & Protocol *(Selected)***
   - A `uv`-managed Python CLI (`uv run xray ...`) backed by a fast disk-backed 16-bit pixel cache (`.xray_cache/`), paired with `.agents/skills/xray-review/SKILL.md` and `AGENTS.md`.
   - **Trade-offs:** Zero API keys or separate billing; transparent, reproducible intermediate renders and commands on disk; natural support for interactive follow-up questions ("zoom closer on the stomach on the left lateral") and parallel second-opinion subagents. Requires running through an agent CLI like Antigravity rather than a standalone unattended script.
2. **Local MCP Server + Repo Skill**
   - Same 16-bit rendering, measurement, and annotation engine exposed as typed MCP tools (`inspect_study`, `render_view`, `measure_mm`, `annotate_view`, `build_report`).
   - **Trade-offs:** Keeps arrays hot in memory and gives typed schemas, but adds MCP configuration/server-reload overhead while the agent still reads rendered PNG files from disk anyway.
3. **Standalone API Agent Script**
   - A self-contained Python program calling Gemini/Claude/OpenAI SDKs in an internal `while` loop until a report is emitted.
   - **Trade-offs:** Runs unattended from a single shell command outside Antigravity, but requires separate API keys/billing and makes interactive follow-up inspection clunkier.

**Why Approach 1 fits best:** Disk-backed 16-bit caching (`.npy` / `.npz`) makes CLI calls fast enough to match an MCP server, avoids API key management, and keeps every intermediate crop and command inspectable.

---

## 5. Decisions Made with the User

- **Architecture:** Approach 1 (`uv` Python CLI + Repo Skill & Protocol).
- **Image & Data Representation:** Keep `.dcm` files untouched as read-only 16-bit masters; render lossless 8-bit PNGs for agent vision inspection, paired with structured JSON metadata/ROI intensity stats and coordinate grids.
- **Final Output:** A radiologist-style report on Tootsie's study (and future studies), optionally incorporating her clinical chart, with cropped and circled/annotated reference images illustrating every key finding.

---

## 6. Designer Calls (Explicitly Marked for User Review)

The following design choices were made on your behalf and are open for your correction:

1. **Unified Source-Pixel Coordinate System *(Our Call)*:**
   Every crop box, grid/ruler tick mark, measurement, and annotation uses **full-resolution source DICOM pixel coordinates `(x, y)`** (`0..width`, `0..height`, top-left origin). When rendering a zoomed crop such as `(x=800, y=400, w=600, h=600)`, its border rulers still display `800..1400` and `400..1000` so the agent never has to translate local crop offsets when placing circles, arrows, or subsequent sub-crops.

2. **Two-Stage Blind-Then-Correlated Review Protocol *(Our Call)*:**
   - **Intake:** Run `inspect` to extract DICOM headers, signalment, spacing, list any discovered clinical chart file paths (`xrays/<Patient>/chart/` or `xrays/<Patient>/<Date>/chart/`), and generate full-study gridded survey PNGs.
   - **Pass 1 (Global Survey) & Pass 2 (Regional Deep-Dives):** Systematically inspect thorax/airways/lungs, cardiac silhouette (+ VHS), axial/appendicular skeleton & joints, and abdomen/organs/GI/urinary tract across all available views using targeted crops and window/CLAHE/invert tweaks *before* reading narrative chart history, logging candidate observations.
   - **Pass 3 (Chart Correlation & Re-Check):** Read optional clinical chart files directly using the agent's multimodal `read_file` tool (no extra PDF/OCR CLI dependencies required; supports `.md`, `.txt`, `.pdf`, `.json`, and lab/chart images from `--chart <path>` or the `chart/` directories), correlate with radiographic findings, run targeted high-zoom re-checks on chart-flagged regions, and visually verify every final annotation.
   - **Pass 4 (Report Synthesis):** Render clean annotated reference figures (`figures/*.png`) and compile `report.md` + self-contained `report.html` under `reports/<Patient>/<Date>/`, keeping intermediate working renders separate under `sessions/<Patient>_<Date>_<run>/`.

3. **Radiology Report Structure *(Our Call)*:**
   - Patient Signalment & Clinical Context (noting whether chart data was provided)
   - Study & Technique Summary (views, kVp, spacing, positioning/exposure quality)
   - Systematic Findings by Anatomical System (Thorax, Cardiovascular/VHS, Musculoskeletal/Spine, Abdomen/GI/Urinary) with inline annotated crops, measurements, and multi-view cross-references
   - Prioritized Radiographic Impressions / Differentials
   - Recommended Follow-Up & Questions for the Veterinarian
   - Clear non-diagnostic veterinary review disclaimer

4. **Git Privacy Defaults *(Our Call)*:**
   Initialize git for code, specs, and skills while `.gitignore` excludes `xrays/`, `reports/`, `sessions/`, `.xray_cache/`, `.venv/`, and `mitm_mcp_traffic.db` so private patient DICOMs, charts, and generated reports are not accidentally committed.

5. **Build Scope vs. First Clinical Review *(Our Call)*:**
   The implementation build delivers the `uv` CLI package, `.agents/skills/xray-review/SKILL.md`, `AGENTS.md`, unit tests, and a read-only smoke test against Tootsie's DICOMs. Running the full 4-pass clinical review to produce `reports/Tootsie_Boos/20261205/report.md` and `report.html` is a separate follow-up execution step after the tooling is verified (at which point the user can optionally supply Tootsie's chart).

---

## 7. What Is Left to the Builder

- Exact Python package/module layout under `src/xray_review/` and CLI framework (`typer` or `argparse`).
- Exact window/CLAHE parameter defaults, preset definitions (`bone`, `lung`, `soft_tissue`, `abdomen`), and optional colormap choices.
- Anti-aliased annotation styling (line thickness scaling, typography, callout label placement, scale bar rendering).
- CSS/print styling for `report.html`.
- Automated test suite (synthetic 16-bit DICOM unit tests for decoding, windowing, coordinate mapping, VHS/distance math, annotations, and HTML bundling, plus a read-only smoke test against Tootsie's study).
