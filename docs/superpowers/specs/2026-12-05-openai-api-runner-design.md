# Standalone OpenAI / OpenAI-Compatible API Runner — Short Design Spec

**Date:** 2026-12-05
**Status:** Draft (Pending User Approval)
**Size:** Small change (1 new dependency `openai>=1.50`, 1 new module `src/xray_review/agent_runner.py`, 1 new CLI subcommand `uv run xray review`, and mock-client unit tests)

---

## 1. Intent & Why
Enable running the iterative 16-bit X-ray review loop directly from the terminal using an `OPENAI_API_KEY` (or any OpenAI-compatible API via `--base-url`), reusing the existing `src/xray_review/` imaging, measurement, citation, annotation, and HTML report functions without requiring an interactive coding-agent harness.

## 2. Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - Add `uv run xray review <study_dir> [--model gpt-4o] [--api-key ...] [--base-url ...] [--reasoning-effort low|medium|high] [--chart <path>] [--out-dir reports/<Patient>/<Date>] [--session-dir sessions/<run>]`.
  - Expose 8 thin tool wrappers directly over our existing functions: `inspect_study`, `render_view`, `sweep_view`, `measure_view`, `cite_finding`, `annotate_view`, `read_chart_file`, and `write_and_compile_report`.
  - Feed every rendered PNG (surveys, crops, sweeps, measurement previews, citations, annotations, and chart images) back to the model as base64 vision images (`image_url`) so it visually inspects its own outputs across turns.
  - Run in an uncapped `while True` loop (**no max turns**) until the model finishes and stops calling tools (or the user interrupts with `Ctrl+C`), logging live per-turn tool activity and cumulative token usage to `stderr` and emitting final JSON (`report_md`, `report_html`, `turns`, `usage`) to `stdout`.
- **Non-Goals:** Multi-SDK native adapters for Anthropic/Google SDKs, automatic PDF-to-text OCR libraries, or hardcoded rigid clinical checklists/disclaimers.
- **Anti-Goals:** Never modify source `.dcm` files; never persist or log API keys; never allow the model to write files outside the configured session and report directories.

## 3. Approaches Considered
1. **Single `openai` SDK with universal Chat Completions + `--base-url` *(Selected)*** — Works out of the box with `OPENAI_API_KEY` and with any OpenAI-compatible provider (OpenRouter, Gemini's OpenAI endpoint, xAI, local servers) with 1 dependency and ~300 lines of code.
2. **Multi-SDK Native Runner (`openai` + `google-genai` + `anthropic`)** — Adds 3 SDKs and 3 message-format adapters for the same underlying X-ray tools; rejected as unnecessary complexity.

## 4. Decisions & Our Calls (Open for Your Correction)
- **Decided with User:** Approach 1 (`openai` SDK + `--base-url`), **no max-turns cap**.
- **Our Calls:**
  1. **Universal `tool` + `user image_url` vision handoff:** After executing tool calls, append each `role: "tool"` JSON result and immediately follow with a `role: "user"` message containing any newly rendered PNGs as `data:image/png;base64,...` (`detail: "high"`), ensuring compatibility across OpenAI and third-party OpenAI-compatible endpoints.
  2. **Env/Flag Config:** Resolve API key from `--api-key` -> `OPENAI_API_KEY` and base URL from `--base-url` -> `OPENAI_BASE_URL`; pass `--reasoning-effort` only when explicitly provided.
  3. **Scoped File Output:** Constrain generated PNGs and reports to `session_dir` / `out_dir` so the agent cannot overwrite source files or `xrays/`.
  4. **Offline Unit Tests:** Test the full multi-turn tool + base64 image loop in `tests/test_agent_runner.py` using a fake OpenAI client (zero real API calls or credits during `uv run pytest`).
