from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from conftest import make_synthetic_dcm
from xray_review.cli import app

runner = CliRunner()
TOOTSIE_DIR = Path(__file__).resolve().parents[1] / "xrays" / "Tootsie_Boos" / "20261205"


def test_cli_end_to_end_synthetic(tmp_path):
    study = tmp_path / "study"
    arr = np.linspace(16000, 48000, 200 * 250, dtype=np.uint16).reshape(200, 250)
    dcm = make_synthetic_dcm(study / "lat.dcm", arr)

    r_ins = runner.invoke(
        app,
        ["inspect", str(study), "--out-dir", str(tmp_path / "session"), "--cache-dir", str(tmp_path / "cache")],
    )
    assert r_ins.exit_code == 0, r_ins.output
    ins_data = json.loads(r_ins.stdout)
    assert Path(ins_data["views"][0]["survey_png"]).exists()

    crop_png = tmp_path / "session" / "crop.png"
    r_ren = runner.invoke(
        app,
        [
            "render",
            str(dcm),
            "--out",
            str(crop_png),
            "--crop",
            "20,20,120,100",
            "--preset",
            "lung",
            "--clahe",
            "2.0",
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )
    assert r_ren.exit_code == 0, r_ren.output
    assert crop_png.exists()

    r_meas = runner.invoke(
        app,
        ["measure", str(dcm), "--p1", "10,10", "--p2", "110,10", "--cache-dir", str(tmp_path / "cache")],
    )
    assert r_meas.exit_code == 0, r_meas.output
    assert json.loads(r_meas.stdout)["distance"]["distance_mm"] == pytest.approx(13.9, abs=0.1)

    fig_png = tmp_path / "report" / "figures" / "f1.png"
    r_ann = runner.invoke(
        app,
        [
            "annotate",
            str(dcm),
            "--out",
            str(fig_png),
            "--crop",
            "10,10,150,150",
            "--circle",
            "80,80,25:Target:#00E5FF",
            "--scale-bar-mm",
            "5",
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )
    assert r_ann.exit_code == 0, r_ann.output
    assert fig_png.exists()

    md_path = tmp_path / "report" / "report.md"
    md_path.write_text("# Test Report\n\n![Finding](figures/f1.png)\n", encoding="utf-8")
    r_rep = runner.invoke(
        app,
        ["report", str(md_path), "--study", str(study), "--cache-dir", str(tmp_path / "cache")],
    )
    assert r_rep.exit_code == 0, r_rep.output
    assert Path(json.loads(r_rep.stdout)["html_path"]).exists()


@pytest.mark.skipif(not TOOTSIE_DIR.exists(), reason="Tootsie DICOM study not present")
def test_tootsie_study_readonly_smoke(tmp_path):
    dcms = sorted(TOOTSIE_DIR.glob("*.dcm"))
    assert len(dcms) == 3
    hashes_before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in dcms}

    r = runner.invoke(
        app,
        ["inspect", str(TOOTSIE_DIR), "--out-dir", str(tmp_path / "smoke"), "--cache-dir", str(tmp_path / "cache")],
    )
    assert r.exit_code == 0, r.output
    payload = json.loads(r.stdout)
    assert len(payload["views"]) == 3
    expected_dims = {
        "U_WHOLE_BODY_LAT_RIGHT": (2885, 2374),
        "U_WHOLE_BODY_VD": (2433, 2896),
        "U_WHOLE_BODY_LAT_LEFT": (2861, 2386),
    }
    for v in payload["views"]:
        assert (v["width"], v["height"]) == expected_dims[v["view_name"]]
        assert Path(v["survey_png"]).exists()

    hashes_after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in dcms}
    assert hashes_before == hashes_after


def test_cli_rejects_partial_measure_flags(tmp_path):
    dcm = make_synthetic_dcm(tmp_path / "m.dcm", np.zeros((64, 64), dtype=np.uint16))
    r1 = runner.invoke(
        app,
        ["measure", str(dcm), "--p1", "10,10", "--p2", "20,10", "--den-p1", "0,0", "--cache-dir", str(tmp_path / "c")],
    )
    assert r1.exit_code != 0
    r2 = runner.invoke(
        app,
        ["measure", str(dcm), "--p1", "10,10", "--p2", "20,10", "--vhs-long", "0,0,10,10", "--cache-dir", str(tmp_path / "c")],
    )
    assert r2.exit_code != 0


def test_cli_sweep_measure_preview_cite_and_panel_commas(tmp_path):
    from PIL import Image

    study = tmp_path / "study"
    arr = np.linspace(16000, 48000, 240 * 300, dtype=np.uint16).reshape(240, 300)
    dcm = make_synthetic_dcm(study / "lat.dcm", arr)
    cache = str(tmp_path / "cache")

    r_ins = runner.invoke(app, ["inspect", str(study), "--out-dir", str(tmp_path / "ins"), "--cache-dir", cache])
    assert r_ins.exit_code == 0, r_ins.output
    survey_name = Path(json.loads(r_ins.stdout)["views"][0]["survey_png"]).name
    assert not survey_name.startswith("01_01_")

    sw_png = tmp_path / "sweep.png"
    r_sw = runner.invoke(app, ["sweep", str(dcm), "--out", str(sw_png), "--crop", "20,20,120,100", "--cache-dir", cache])
    assert r_sw.exit_code == 0, r_sw.output
    assert sw_png.exists()

    prev_png = tmp_path / "measure_prev.png"
    r_mp = runner.invoke(
        app,
        ["measure", str(dcm), "--p1", "40,40", "--p2", "120,40", "--preview", str(prev_png), "--cache-dir", cache],
    )
    assert r_mp.exit_code == 0, r_mp.output
    assert Path(json.loads(r_mp.stdout)["preview_png"]).exists()

    cite_png = tmp_path / "cite_c1.png"
    r_ct = runner.invoke(
        app,
        [
            "cite",
            str(dcm),
            "--out",
            str(cite_png),
            "--circle",
            "140,120,20:Finding:#FF3366",
            "--id",
            "C1",
            "--scale-bar-mm",
            "5",
            "--cache-dir",
            cache,
        ],
    )
    assert r_ct.exit_code == 0, r_ct.output
    assert cite_png.exists()

    p1, p2 = tmp_path / "p1.png", tmp_path / "p2.png"
    Image.new("RGB", (100, 100), (20, 20, 20)).save(p1)
    Image.new("RGB", (100, 100), (60, 60, 60)).save(p2)
    combo_png = tmp_path / "combo.png"
    r_pan = runner.invoke(
        app,
        [
            "annotate",
            "--panel",
            f"{p1}::View 1, Left",
            "--panel",
            f"{p2}::View 2, Right",
            "--out",
            str(combo_png),
        ],
    )
    assert r_pan.exit_code == 0, r_pan.output
    assert json.loads(r_pan.stdout)["panels"] == 2
    assert combo_png.exists()


def test_cli_tile_and_compare_roi(tmp_path):
    arr = np.full((200, 260), 16000, dtype=np.uint16)
    arr[30:170, 40:220] = 26000
    arr[40:90, 140:190] = 34000
    dcm = make_synthetic_dcm(tmp_path / "t.dcm", arr)
    cache = str(tmp_path / "cache")

    r_tile = runner.invoke(
        app,
        ["tile", str(dcm), "--out-dir", str(tmp_path / "tiles"), "--rows", "2", "--cols", "2", "--preset", "mediastinum", "--cache-dir", cache],
    )
    assert r_tile.exit_code == 0, r_tile.output
    tile_data = json.loads(r_tile.stdout)
    assert len(tile_data["tiles"]) == 4
    assert all(Path(t["output_path"]).exists() for t in tile_data["tiles"])

    prev = tmp_path / "cmp_prev.png"
    r_cmp = runner.invoke(
        app,
        [
            "compare-roi",
            str(dcm),
            "--box1",
            "50,40,50,50",
            "--box2",
            "140,40,50,50",
            "--label1",
            "right",
            "--label2",
            "left",
            "--preview",
            str(prev),
            "--cache-dir",
            cache,
        ],
    )
    assert r_cmp.exit_code == 0, r_cmp.output
    cmp_data = json.loads(r_cmp.stdout)
    assert cmp_data["comparison"]["mean_diff"] == pytest.approx(8000.0)
    assert Path(cmp_data["preview_png"]).exists()
