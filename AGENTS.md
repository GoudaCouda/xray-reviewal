# Repository Guidelines (`xray-reviewal`)

This repository provides an iterative 16-bit DICOM veterinary radiology review CLI (`uv run xray ...`) and workflow skill (`.agents/skills/xray-review/SKILL.md`).

## Core Rules
- **Source `.dcm` files under `xrays/` are strictly read-only.** Never modify, overwrite, or resave them.
- **Always render from 16-bit source:** Use `uv run xray render` or `uv run xray annotate` against the `.dcm` file (backed by `.xray_cache/`), never by re-processing an exported 8-bit PNG.
- **Unified source-pixel coordinates:** All `--crop`, `measure`, `cite`, and `annotate` `(x, y)` coordinates use full-resolution source DICOM pixel coordinates (`0..width`, `0..height`). Read coordinates directly from gridded working PNGs.
- **Check contrast telemetry:** `render`/`sweep`/`tile` return `roi_stats` (`bits_stored`, `window_low`, `window_high`, `clipped_black_pct`, `clipped_white_pct`, `percentiles`) so you can see when dense or aerated zones clip and target them with custom windows; `compare-roi` returns `diff_pct_of_range` and `effect_size`.
- **Verify every report figure visually:** Inspect every `figures/*.png` via `read_file` before compiling `report.html`.
- **Keep patient data private:** `xrays/`, `reports/`, `sessions/`, and `.xray_cache/` are git-ignored. Never force-add patient files.

## Commands
- Run test suite: `uv run pytest -v`
- Inspect study: `uv run xray inspect <study_dir> --out-dir sessions/<run>`
- Render working crop: `uv run xray render <dcm> --out <png> --crop x,y,w,h --preset lung`
- 2x2 multi-window contact sheet: `uv run xray sweep <dcm> --out <png> --crop x,y,w,h`
- Overlapping foreground tiles: `uv run xray tile <dcm> --out-dir <dir> --rows 2 --cols 2 --preset mediastinum`
- 16-bit ROI density symmetry check: `uv run xray compare-roi <dcm> --box1 x,y,w,h --box2 x,y,w,h --preview <png>`
- Measure / VHS with preview: `uv run xray measure <dcm> --p1 x1,y1 --p2 x2,y2 --preview <png>`
- Auto-framed citation figure (overview locator + zoom): `uv run xray cite <dcm> --out <png> --circle cx,cy,r:Label:#FF3366 --id C1 --scale-bar-mm 10`
- Annotate figure: `uv run xray annotate <dcm> --out <png> --crop x,y,w,h --circle cx,cy,r:Label:#00E5FF`
- Compile HTML report: `uv run xray report reports/<Patient>/<Date>/report.md --study <study_dir>`
- Standalone API review (OpenAI or OpenAI-compatible): `uv run xray review <study_dir> --model gpt-4o [--base-url <url>] [--api-key <key>]`
