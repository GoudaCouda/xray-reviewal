from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from conftest import make_synthetic_dcm
from xray_review.agent_runner import ReviewRunConfig, run_api_review
from xray_review.cli import app

runner = CliRunner()


def _make_fake_response(
    *,
    content: str | None = None,
    tool_calls: list[tuple[str, str, dict]] | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 40,
):
    tc_objs = None
    if tool_calls:
        tc_objs = [
            SimpleNamespace(
                id=call_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=json.dumps(args)),
            )
            for call_id, name, args in tool_calls
        ]
    msg = SimpleNamespace(role="assistant", content=content, tool_calls=tc_objs)
    choice = SimpleNamespace(message=msg)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


class _FakeOpenAIClient:
    def __init__(self, responses: list):
        self._responses = list(responses)
        self.recorded_messages: list[list[dict]] = []
        self.recorded_kwargs: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.recorded_kwargs.append(kwargs)
        self.recorded_messages.append(list(kwargs["messages"]))
        return self._responses.pop(0)


def test_run_api_review_multi_turn_loop_and_base64_images(tmp_path):
    study = tmp_path / "study"
    arr = np.linspace(16000, 48000, 200 * 240, dtype=np.uint16).reshape(200, 240)
    dcm = make_synthetic_dcm(study / "lat.dcm", arr)

    responses = [
        _make_fake_response(tool_calls=[("c1", "inspect_study", {})]),
        _make_fake_response(
            tool_calls=[
                ("c2", "sweep_view", {"dcm_path": str(dcm), "filename": "sweep_1.png", "crop": [20, 20, 120, 100]}),
                (
                    "c3",
                    "measure_view",
                    {"dcm_path": str(dcm), "p1": [40, 40], "p2": [140, 40], "preview_filename": "meas_1.png"},
                ),
                (
                    "c4",
                    "cite_finding",
                    {
                        "dcm_path": str(dcm),
                        "filename": "fig1_spot.png",
                        "cite_id": "C1",
                        "targets": [{"kind": "circle", "points": [[100, 100]], "radius": 20, "text": "Spot"}],
                        "scale_bar_mm": 5.0,
                    },
                ),
            ]
        ),
        _make_fake_response(
            tool_calls=[
                (
                    "c5",
                    "write_and_compile_report",
                    {
                        "markdown": "# API Radiology Review\n\n![Spot](figures/fig1_spot.png)\n",
                        "title": "API Review",
                    },
                )
            ]
        ),
        _make_fake_response(content="Review complete. Compiled report.md and report.html."),
    ]
    fake_client = _FakeOpenAIClient(responses)

    cfg = ReviewRunConfig(
        study_path=study,
        out_dir=tmp_path / "report",
        session_dir=tmp_path / "session",
        cache_dir=tmp_path / "cache",
        model="gpt-4o",
        reasoning_effort="medium",
    )
    res = run_api_review(cfg, client=fake_client)

    assert res.turns == 4
    assert res.report_md is not None and res.report_md.is_file()
    assert res.report_html is not None and res.report_html.is_file()
    assert "data:image/png;base64," in res.report_html.read_text(encoding="utf-8")
    assert res.usage["total_tokens"] == 4 * 140
    assert fake_client.recorded_kwargs[0]["reasoning_effort"] == "medium"

    # Turn 2 messages must include the base64 survey PNG attached as a user image_url message
    turn2_msgs = fake_client.recorded_messages[1]
    image_urls = [
        part["image_url"]["url"]
        for m in turn2_msgs
        if m.get("role") == "user" and isinstance(m.get("content"), list)
        for part in m["content"]
        if part.get("type") == "image_url"
    ]
    assert any(u.startswith("data:image/png;base64,") for u in image_urls)


def test_agent_runner_blocks_path_escape(tmp_path):
    study = tmp_path / "study"
    dcm = make_synthetic_dcm(study / "lat.dcm", np.zeros((64, 64), dtype=np.uint16))
    responses = [
        _make_fake_response(
            tool_calls=[
                ("c1", "render_view", {"dcm_path": str(dcm), "filename": "../../escaped.png", "preset": "survey"})
            ]
        ),
        _make_fake_response(content="Stopped after error."),
    ]
    fake_client = _FakeOpenAIClient(responses)
    cfg = ReviewRunConfig(
        study_path=study,
        out_dir=tmp_path / "report",
        session_dir=tmp_path / "session",
        cache_dir=tmp_path / "cache",
        model="gpt-4o",
    )
    run_api_review(cfg, client=fake_client)
    assert not (tmp_path / "escaped.png").exists()
    tool_msgs = [m for m in fake_client.recorded_messages[1] if m.get("role") == "tool"]
    assert "error" in json.loads(tool_msgs[0]["content"])


def test_cli_review_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    study = tmp_path / "study"
    make_synthetic_dcm(study / "lat.dcm", np.zeros((64, 64), dtype=np.uint16))
    r = runner.invoke(app, ["review", str(study)])
    assert r.exit_code != 0
    assert "api key" in r.output.lower() or "openai_api_key" in r.output.lower()


def test_run_dual_read_review_parallel_followup_and_adjudication(tmp_path):
    import threading
    from xray_review.agent_runner import run_dual_read_review

    study = tmp_path / "study"
    arr = np.linspace(16000, 48000, 200 * 240, dtype=np.uint16).reshape(200, 240)
    dcm = make_synthetic_dcm(study / "lat.dcm", arr)

    lock = threading.Lock()
    recorded_calls: list[list[dict]] = []

    def _smart_create(**kwargs):
        msgs = list(kwargs["messages"])
        with lock:
            recorded_calls.append(msgs)
        sys_text = msgs[0]["content"]
        last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
        last_user_str = last_user if isinstance(last_user, str) else json.dumps(last_user)
        has_tool_result = any(m["role"] == "tool" for m in msgs)

        # Inconsistency extractor (no tools passed)
        if "tools" not in kwargs or not kwargs["tools"]:
            return _make_fake_response(
                content=json.dumps(
                    [{"region": "cranial thorax", "coords": "100,100", "question": "Opacity vs overlap"}]
                )
            )

        # Stage 3 Main Agent
        if "Final Synthesizer" in sys_text:
            if not has_tool_result:
                return _make_fake_response(
                    tool_calls=[
                        (
                            "m1",
                            "cite_finding",
                            {
                                "dcm_path": str(dcm),
                                "filename": "fig_final.png",
                                "cite_id": "C1",
                                "targets": [{"kind": "circle", "points": [[100, 100]], "radius": 20, "text": "Region"}],
                            },
                        )
                    ]
                )
            if not any(m["role"] == "tool" and "html_path" in m["content"] for m in msgs):
                return _make_fake_response(
                    tool_calls=[
                        (
                            "m2",
                            "write_and_compile_report",
                            {"markdown": "# Dual-Read Report\n\n![C1](figures/fig_final.png)\n", "title": "Dual"},
                        )
                    ]
                )
            return _make_fake_response(content="Dual-read synthesis complete.")

        # Stage 2 Follow-up on Readers A & B
        if "inconsistenc" in last_user_str.lower():
            if not any(m["role"] == "tool" and "cite_followup" in m["content"] for m in msgs):
                return _make_fake_response(
                    tool_calls=[
                        (
                            "f1",
                            "cite_finding",
                            {
                                "dcm_path": str(dcm),
                                "filename": "cite_followup.png",
                                "targets": [{"kind": "circle", "points": [[100, 100]], "radius": 20, "text": "Evidence"}],
                            },
                        )
                    ]
                )
            return _make_fake_response(content="Cited supporting and opposing visual cues for cranial thorax.")

        # Stage 1 Blind Readers A & B
        if not has_tool_result:
            return _make_fake_response(tool_calls=[("s1", "inspect_study", {})])
        return _make_fake_response(content="Independent blind read summary with (100, 100) observation.")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_smart_create)))
    cfg = ReviewRunConfig(
        study_path=study,
        out_dir=tmp_path / "report",
        session_dir=tmp_path / "session",
        cache_dir=tmp_path / "cache",
        model="gpt-4o",
    )
    res = run_dual_read_review(cfg, client=fake_client)

    assert res.report_md is not None and res.report_md.is_file()
    assert res.report_html is not None and res.report_html.is_file()
    assert res.turns >= 8  # Stage 1 (A+B) + extractor + Stage 2 (A+B) + Stage 3 (Main)
    assert res.usage["total_tokens"] == res.turns * 140
    # Main Agent's initial prompt must include attached base64 citation PNGs from Stage 2 readers
    main_calls = [c for c in recorded_calls if "Final Synthesizer" in c[0]["content"]]
    assert main_calls
    main_init_imgs = [
        part["image_url"]["url"]
        for m in main_calls[0]
        if m.get("role") == "user" and isinstance(m.get("content"), list)
        for part in m["content"]
        if part.get("type") == "image_url"
    ]
    assert len(main_init_imgs) >= 2 and all(u.startswith("data:image/png;base64,") for u in main_init_imgs)


def test_agent_runner_supports_per_tool_low_detail_and_self_contained_prompts(tmp_path):
    from xray_review.agent_runner import _SYSTEM_PROMPT

    study = tmp_path / "study"
    dcm = make_synthetic_dcm(study / "lat.dcm", np.linspace(16000, 48000, 120 * 160, dtype=np.uint16).reshape(120, 160))

    responses = [
        _make_fake_response(
            tool_calls=[
                ("c1", "render_view", {"dcm_path": str(dcm), "filename": "check_crop.png", "crop": [10, 10, 80, 80], "detail": "low"}),
                ("c2", "cite_finding", {"dcm_path": str(dcm), "filename": "final_c1.png", "targets": [{"kind": "circle", "points": [[50, 50]], "radius": 15, "text": "Spot"}]}),
            ]
        ),
        _make_fake_response(content="Done."),
    ]
    fake_client = _FakeOpenAIClient(responses)
    cfg = ReviewRunConfig(
        study_path=study,
        out_dir=tmp_path / "report",
        session_dir=tmp_path / "session",
        cache_dir=tmp_path / "cache",
        model="gpt-4o",
        image_detail="high",
    )
    run_api_review(cfg, client=fake_client)

    turn2_msgs = fake_client.recorded_messages[1]
    details = [
        part["image_url"]["detail"]
        for m in turn2_msgs
        if m.get("role") == "user" and isinstance(m.get("content"), list)
        for part in m["content"]
        if part.get("type") == "image_url"
    ]
    assert details == ["low", "high"]
    assert "clipped_white_pct" in _SYSTEM_PROMPT
    assert "detail" in _SYSTEM_PROMPT and "low" in _SYSTEM_PROMPT
    assert "compare_rois" in _SYSTEM_PROMPT and "effect_size" in _SYSTEM_PROMPT
