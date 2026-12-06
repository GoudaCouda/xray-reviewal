from __future__ import annotations

import pytest
from PIL import Image

from xray_review.reporting import build_html_report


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


def test_report_escapes_html_in_title_and_metadata(tmp_path):
    md = tmp_path / "sec.md"
    md.write_text("# Safe Report\n", encoding="utf-8")
    html = build_html_report(md, title="<script>alert(1)</script>").read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
