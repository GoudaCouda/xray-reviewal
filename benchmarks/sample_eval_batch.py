#!/usr/bin/env python3
"""Sample balanced, randomized blind evaluation batches from VetXRay (pets) and LIDC-IDRI (humans).

Creates:
  1. Neutral blinded DICOM folders under xrays/<batch_name>/Case_01 ... Case_N
  2. An isolated ground-truth dossier under <gt_dir>/<batch_name>/ (hidden from blind reviewers)
     containing exact VetXRay radiologist tags, LIDC-IDRI biopsy/resection pathology,
     CT-verified nodule dimensions/anatomical lobes, and annotated CT reference slices.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import struct
import subprocess
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pydicom
from PIL import Image, ImageDraw

ZENODO_RECORD = "23762009"
ZENODO_BASE = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files"
VETXRAY_ZIPS = [
    "RX_1(1).zip",
    "RX_2.zip",
    "RX_3.zip",
    "RX_4.zip",
    "RX_5.zip",
]
TCIA_BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
LIDC_DIAG_URL = "https://raw.githubusercontent.com/Samyak-Surti/LungCancerDetection/master/tcia-diagnosis-data-2012-04-20.xls"
LIDC_LIST32_URL = "http://www.via.cornell.edu/lidc/list3.2.csv"


def _curl_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl.exe", "-sL", "-o", str(dest), url], check=True)


def _curl_range(url: str, start: int, end: int) -> bytes:
    res = subprocess.run(["curl.exe", "-sL", "-r", f"{start}-{end}", url], capture_output=True, check=True)
    return res.stdout


def _get_content_length(url: str) -> int:
    res = subprocess.run(["curl.exe", "-sIL", url], capture_output=True, text=True, check=True)
    length = 0
    for line in res.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            length = int(line.split(":")[1].strip())
    if length <= 0:
        raise RuntimeError(f"Failed to determine Content-Length for {url}")
    return length


def _parse_zip_central_directory(url: str) -> dict[str, dict[str, Any]]:
    size = _get_content_length(url)
    tail_start = max(0, size - 65536)
    tail = _curl_range(url, tail_start, size - 1)
    eocd_idx = tail.rfind(b"PK\x05\x06")
    if eocd_idx < 0:
        raise RuntimeError(f"EOCD not found in {url}")
    _, _, _, _, n_tot, cd_size, cd_offset, _ = struct.unpack("<IHHHHIIH", tail[eocd_idx : eocd_idx + 22])
    if cd_offset == 0xFFFFFFFF or n_tot == 0xFFFF:
        z64_loc = tail.rfind(b"PK\x06\x07")
        _, _, z64_eocd_offset, _ = struct.unpack("<IIQI", tail[z64_loc : z64_loc + 20])
        z64 = _curl_range(url, z64_eocd_offset, z64_eocd_offset + 56)
        _, _, _, _, _, _, _, n_tot, cd_size, cd_offset = struct.unpack("<IQHHIIQQQQ", z64[:56])

    cd = _curl_range(url, cd_offset, cd_offset + cd_size - 1)
    entries: dict[str, dict[str, Any]] = {}
    pos = 0
    while pos < len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _sig,
            _ver_made,
            _ver_req,
            _flag,
            method,
            _mtime,
            _mdate,
            _crc,
            comp_size,
            uncomp_size,
            fn_len,
            ex_len,
            cm_len,
            _disk,
            _iattr,
            _eattr,
            local_off,
        ) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[pos : pos + 46])
        fn = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        extra = cd[pos + 46 + fn_len : pos + 46 + fn_len + ex_len]
        if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF or local_off == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                eid, esz = struct.unpack("<HH", extra[ep : ep + 4])
                if eid == 0x0001:
                    edata = extra[ep + 4 : ep + 4 + esz]
                    idx = 0
                    if uncomp_size == 0xFFFFFFFF:
                        uncomp_size = struct.unpack("<Q", edata[idx : idx + 8])[0]
                        idx += 8
                    if comp_size == 0xFFFFFFFF:
                        comp_size = struct.unpack("<Q", edata[idx : idx + 8])[0]
                        idx += 8
                    if local_off == 0xFFFFFFFF:
                        local_off = struct.unpack("<Q", edata[idx : idx + 8])[0]
                        idx += 8
                    break
                ep += 4 + esz

        basename = Path(fn).name
        entries[basename] = {
            "full_name": fn,
            "method": method,
            "comp_size": comp_size,
            "uncomp_size": uncomp_size,
            "local_off": local_off,
        }
        pos += 46 + fn_len + ex_len + cm_len
    return entries


def _extract_zip_member(url: str, entry: dict[str, Any], out_path: Path) -> None:
    off = int(entry["local_off"])
    comp_size = int(entry["comp_size"])
    hdr_and_data = _curl_range(url, off, off + 30 + 512 + comp_size - 1)
    if hdr_and_data[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Bad local header for {entry['full_name']}")
    fn_len, ex_len = struct.unpack("<HH", hdr_and_data[26:30])
    start = 30 + fn_len + ex_len
    payload = hdr_and_data[start : start + comp_size]
    method = int(entry["method"])
    if method == 0:
        raw = payload
    elif method == 8:
        raw = zlib.decompress(payload, -zlib.MAX_WBITS)
    else:
        raise ValueError(f"Unsupported ZIP compression method: {method}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)


def _ensure_vetxray_index(cache_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = cache_dir / "vetxray_tags.xlsx"
    folds_path = cache_dir / "technical_validation_folds.csv"
    zip_idx_path = cache_dir / "vetxray_zip_index.json"

    if not xlsx_path.exists():
        _curl_download(f"{ZENODO_BASE}/File%20list%20with%20tags(1).xlsx/content", xlsx_path)
    if not folds_path.exists():
        _curl_download(f"{ZENODO_BASE}/technical_validation_folds.csv/content", folds_path)

    if zip_idx_path.exists():
        zip_index = json.loads(zip_idx_path.read_text(encoding="utf-8"))
    else:
        zip_index = {}
        for zname in VETXRAY_ZIPS:
            url = f"{ZENODO_BASE}/{zname}/content"
            print(f"Indexing {zname} central directory...")
            entries = _parse_zip_central_directory(url)
            for fn, meta in entries.items():
                zip_index[fn] = {"zip_url": url, "zip_name": zname, **meta}
        zip_idx_path.write_text(json.dumps(zip_index), encoding="utf-8")
        print(f"Cached VetXRay index: {len(zip_index)} files across {len(VETXRAY_ZIPS)} archives.")

    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb["Sheet1"]
    rows_by_fn: dict[str, dict[str, Any]] = {}
    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        fn, breed, specie, proj, qual, tag = r
        tags = [t.strip() for t in str(tag).split("|") if t.strip()]
        rows_by_fn[str(fn)] = {
            "file": str(fn),
            "breed": str(breed),
            "species": str(specie),
            "projection": str(proj),
            "quality": str(qual),
            "tags": tags,
        }

    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(folds_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fn = r["FileName"]
            if fn in rows_by_fn and fn in zip_index:
                by_pid[str(r["PatientID"])].append(rows_by_fn[fn])

    return zip_index, by_pid


def _ensure_lidc_index(cache_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    import xlrd

    cache_dir.mkdir(parents=True, exist_ok=True)
    xls_path = cache_dir / "tcia-diagnosis-data-2012-04-20.xls"
    list32_path = cache_dir / "list3.2.csv"
    cxr_cache_path = cache_dir / "lidc_cxr_series.json"

    if not xls_path.exists():
        urllib.request.urlretrieve(LIDC_DIAG_URL, xls_path)
    if not list32_path.exists():
        urllib.request.urlretrieve(LIDC_LIST32_URL, list32_path)

    if cxr_cache_path.exists():
        cxr_by_pid = json.loads(cxr_cache_path.read_text(encoding="utf-8"))
    else:
        dx = json.loads(urllib.request.urlopen(f"{TCIA_BASE}/getSeries?Collection=LIDC-IDRI&Modality=DX", timeout=30).read().decode())
        cr = json.loads(urllib.request.urlopen(f"{TCIA_BASE}/getSeries?Collection=LIDC-IDRI&Modality=CR", timeout=30).read().decode())
        cxr_by_pid = defaultdict(list)
        for s in dx + cr:
            cxr_by_pid[s["PatientID"]].append(s)
        cxr_cache_path.write_text(json.dumps(cxr_by_pid), encoding="utf-8")

    nods_by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(list32_path, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            c = r["case"].strip().zfill(4)
            nods_by_pid[f"LIDC-IDRI-{c}"].append(r)

    wb = xlrd.open_workbook(xls_path)
    sh = wb.sheet_by_index(0)
    cases: dict[str, dict[str, Any]] = {}
    for i in range(1, sh.nrows):
        r = sh.row_values(i)
        pid = str(r[0]).strip()
        if pid not in cxr_by_pid:
            continue
        diag = int(r[1]) if r[1] != "" else 0
        method = int(r[2]) if r[2] != "" else 0
        cases[pid] = {
            "patient_id": pid,
            "diagnosis_code": diag,
            "diagnosis_method": method,
            "primary_site_note": str(r[3]).strip(),
            "cxr_series": cxr_by_pid[pid],
            "nodules_list32": nods_by_pid.get(pid, []),
        }
    return cases, nods_by_pid


def _fetch_json(url: str) -> Any:
    return json.loads(urllib.request.urlopen(url, timeout=30).read().decode())


def _verify_lidc_ct_ground_truth(pid: str, nodules: list[dict[str, Any]], cache_dir: Path, gt_ct_dir: Path) -> dict[str, Any]:
    series = _fetch_json(f"{TCIA_BASE}/getSeries?Collection=LIDC-IDRI&PatientID={pid}")
    ct_series = [s for s in series if s.get("Modality") == "CT"]
    if not ct_series:
        return {"ct_series_uid": None, "nodules": nodules}
    # Prefer the largest CT series (primary thin-slice chest CT)
    ct_series.sort(key=lambda s: int(s.get("ImageCount", 0)), reverse=True)
    ct_uid = ct_series[0]["SeriesInstanceUID"]

    zpath = cache_dir / "ct_zips" / f"{pid}_ct.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    if not zpath.exists():
        _curl_download(f"{TCIA_BASE}/getImage?SeriesInstanceUID={ct_uid}", zpath)

    slices_meta = []
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            if not name.lower().endswith(".dcm"):
                continue
            with zf.open(name) as f:
                ds = pydicom.dcmread(f, stop_before_pixels=True)
                inst = int(getattr(ds, "InstanceNumber", -1))
                ipp = [float(x) for x in getattr(ds, "ImagePositionPatient", [0, 0, 0])]
                slices_meta.append((inst, ipp[2], name))

        # Sort cranial -> caudal (descending Z) to match list3.2.csv slice numbering
        slices_cranial_to_caudal = sorted(slices_meta, key=lambda t: t[1], reverse=True)
        by_inst = {t[0]: (t[1], t[2]) for t in slices_meta}
        min_z = min(t[1] for t in slices_meta)
        max_z = max(t[1] for t in slices_meta)

        verified_nodules = []
        gt_ct_dir.mkdir(parents=True, exist_ok=True)
        for idx, n in enumerate(nodules, 1):
            sl = int(n["slice no."])
            x = float(n["x loc."])
            y = float(n["y loc."])
            diam = float(n["eq. diam."])
            vol = float(n["volume"])

            # list3.2.csv uses 1-based cranial-to-caudal slice index; validate via HU at (x, y)
            cand_names = []
            if 1 <= sl <= len(slices_cranial_to_caudal):
                cand_names.append(("cranial_index", slices_cranial_to_caudal[sl - 1]))
            if sl in by_inst:
                cand_names.append(("instance_num", (sl, by_inst[sl][0], by_inst[sl][1])))

            best_choice = cand_names[0]
            best_hu = -9999.0
            for label, item in cand_names:
                _, _, cname = item
                with zf.open(cname) as f:
                    cds = pydicom.dcmread(f)
                arr = cds.pixel_array.astype(np.float32) * float(getattr(cds, "RescaleSlope", 1.0)) + float(
                    getattr(cds, "RescaleIntercept", 0.0)
                )
                xi, yi = int(round(x)), int(round(y))
                patch = arr[max(0, yi - 6) : yi + 7, max(0, xi - 6) : xi + 7]
                mean_hu = float(patch.mean()) if patch.size else -1000.0
                if mean_hu > best_hu:
                    best_hu = mean_hu
                    best_choice = (label, item)

            match_mode, (matched_inst, z_val, matched_name) = best_choice
            with zf.open(matched_name) as f:
                ds = pydicom.dcmread(f)
            px_sp = [float(v) for v in ds.PixelSpacing]
            ipp = [float(v) for v in ds.ImagePositionPatient]
            iop = [float(v) for v in ds.ImageOrientationPatient]
            frac_cranial = (z_val - min_z) / max(max_z - min_z, 1.0)
            pat_x = ipp[0] + x * px_sp[1] * iop[0]
            side = "Left lung" if pat_x > 0 else "Right lung"
            zone = "Upper" if frac_cranial > 0.66 else ("Mid" if frac_cranial > 0.33 else "Lower")
            ap_pos = "Posterior" if y > ds.Rows / 2 else "Anterior"

            arr = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1.0)) + float(
                getattr(ds, "RescaleIntercept", 0.0)
            )
            norm = np.clip((arr - (-1350.0)) / 1500.0, 0.0, 1.0)
            u8 = np.round(norm * 255.0).astype(np.uint8)
            im = Image.fromarray(np.stack([u8, u8, u8], axis=-1))
            draw = ImageDraw.Draw(im)
            r_px = max(8, int(round((diam / 2.0) / px_sp[0])) + 6)
            draw.ellipse([x - r_px, y - r_px, x + r_px, y + r_px], outline=(255, 60, 60), width=2)
            draw.text((8, 8), f"{pid} inst={matched_inst} ({side}, {zone}) {diam:.1f}mm", fill=(0, 229, 255))
            ct_png = gt_ct_dir / f"{pid}_nod{idx}_inst{matched_inst}.png"
            im.save(ct_png)

            verified_nodules.append(
                {
                    **n,
                    "eq_diam_mm": round(diam, 3),
                    "volume_mm3": round(vol, 2),
                    "verified_inst": matched_inst,
                    "verified_z": round(z_val, 2),
                    "verified_frac_cranial": round(frac_cranial, 3),
                    "verified_side": side,
                    "verified_zone": zone,
                    "verified_ap": ap_pos,
                    "matched_via": match_mode,
                    "roi_mean_hu": round(best_hu, 1),
                    "ct_ref_png": str(ct_png),
                }
            )
    return {"ct_series_uid": ct_uid, "ct_total_slices": len(slices_meta), "nodules": verified_nodules}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a fresh blinded veterinary + human evaluation batch.")
    parser.add_argument("--batch-name", required=True, help="Subfolder name under xrays/ (e.g. Eval_Batch_02).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    parser.add_argument("--n-pet-pos", type=int, default=2, help="Number of VetXRay mass cases.")
    parser.add_argument("--n-pet-neg", type=int, default=1, help="Number of VetXRay healthy no_finding controls.")
    parser.add_argument("--n-human-pos", type=int, default=2, help="Number of LIDC-IDRI confirmed primary lung cancer cases.")
    parser.add_argument("--n-human-neg", type=int, default=1, help="Number of LIDC-IDRI benign/non-malignant controls.")
    parser.add_argument("--exclude", nargs="*", default=[], help="Optional patient IDs to exclude.")
    parser.add_argument("--cache-dir", type=Path, default=Path("sessions/_benchmark_cache"), help="Metadata/zip index cache.")
    parser.add_argument("--gt-dir", type=Path, default=Path("sessions/_ground_truth"), help="Isolated ground truth output dir.")
    parser.add_argument("--xrays-dir", type=Path, default=Path("xrays"), help="Root xrays directory.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    excluded = set(args.exclude)

    print("1/4 Loading VetXRay index...")
    vet_zip_idx, vet_by_pid = _ensure_vetxray_index(args.cache_dir)

    pet_pos_pool = []
    pet_neg_pool = []
    for pid, views in sorted(vet_by_pid.items()):
        if pid in excluded:
            continue
        good = [v for v in views if v["quality"] != "exclude" and "exclude" not in v["tags"]]
        projs = {v["projection"] for v in good}
        if len(good) < 2 or not ({"LL", "DV"} <= projs or {"LL", "VD"} <= projs or len(projs) >= 2):
            continue
        if any("mass" in v["tags"] for v in good):
            # Prefer clean multi-view studies (<=6 views so runtime stays crisp)
            if len(good) <= 6 and sum(1 for v in good if v["quality"] == "correct") >= 2:
                pet_pos_pool.append((pid, good))
        elif all(v["tags"] == ["no_finding"] and v["quality"] == "correct" for v in good):
            if 2 <= len(good) <= 4:
                pet_neg_pool.append((pid, good))

    print(f"   VetXRay eligible pools: {len(pet_pos_pool)} multi-view mass | {len(pet_neg_pool)} clean no_finding")

    print("2/4 Loading LIDC-IDRI index...")
    lidc_cases, _ = _ensure_lidc_index(args.cache_dir)
    human_pos_pool = []
    human_neg_pool = []
    for pid, info in sorted(lidc_cases.items()):
        if pid in excluded:
            continue
        multi_cxr = [s for s in info["cxr_series"] if int(s.get("ImageCount", 0)) >= 2]
        if not multi_cxr:
            continue
        if info["diagnosis_code"] == 2 and info["diagnosis_method"] in (2, 3) and info["nodules_list32"]:
            # Require at least one nodule >= 8 mm so radiographic detection is clinically meaningful
            max_d = max(float(n["eq. diam."]) for n in info["nodules_list32"])
            if max_d >= 8.0:
                human_pos_pool.append(info)
        elif info["diagnosis_code"] == 1:
            human_neg_pool.append(info)

    print(f"   LIDC-IDRI eligible pools: {len(human_pos_pool)} confirmed NSCLC >=8mm | {len(human_neg_pool)} benign controls")

    sel_pet_pos = rng.sample(pet_pos_pool, min(args.n_pet_pos, len(pet_pos_pool)))
    sel_pet_neg = rng.sample(pet_neg_pool, min(args.n_pet_neg, len(pet_neg_pool)))
    sel_hum_pos = rng.sample(human_pos_pool, min(args.n_human_pos, len(human_pos_pool)))
    sel_hum_neg = rng.sample(human_neg_pool, min(args.n_human_neg, len(human_neg_pool)))

    staged_items = (
        [("pet_pos", p) for p in sel_pet_pos]
        + [("pet_neg", p) for p in sel_pet_neg]
        + [("human_pos", h) for h in sel_hum_pos]
        + [("human_neg", h) for h in sel_hum_neg]
    )
    rng.shuffle(staged_items)

    batch_xray_dir = args.xrays_dir / args.batch_name
    batch_gt_dir = args.gt_dir / args.batch_name
    batch_gt_dir.mkdir(parents=True, exist_ok=True)
    gt_ct_dir = batch_gt_dir / "gt_ct"

    manifest: dict[str, Any] = {
        "batch_name": args.batch_name,
        "seed": args.seed,
        "cases": {},
    }
    blind_paths: list[str] = []

    print(f"3/4 Staging {len(staged_items)} randomized blind cases under {batch_xray_dir}...")
    for idx, (category, payload) in enumerate(staged_items, 1):
        case_id = f"Case_{idx:02d}"
        case_dir = batch_xray_dir / case_id
        blind_paths.append(str(case_dir).replace("\\", "/"))

        if category.startswith("pet_"):
            pid, views = payload
            staged_views = []
            for v_idx, v in enumerate(views, 1):
                fn = v["file"]
                zmeta = vet_zip_idx[fn]
                tmp_dcm = args.cache_dir / "vet_dcms" / fn
                if not tmp_dcm.exists():
                    _extract_zip_member(zmeta["zip_url"], zmeta, tmp_dcm)
                ds = pydicom.dcmread(tmp_dcm, stop_before_pixels=True)
                sdate = str(getattr(ds, "StudyDate", "") or "study").strip()
                dst = case_dir / sdate / f"view_{v_idx:02d}.dcm"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tmp_dcm, dst)
                staged_views.append({**v, "staged_rel_path": str(dst.relative_to(case_dir)).replace("\\", "/"), "study_date": sdate})

            manifest["cases"][case_id] = {
                "category": category,
                "domain": "veterinary",
                "source": "VetXRay (Zenodo 23762009)",
                "source_patient_id": pid,
                "species": views[0]["species"],
                "breed": views[0]["breed"],
                "views": staged_views,
            }
        else:
            info = payload
            pid = info["patient_id"]
            # Prefer DX 2-view series
            cxr_candidates = sorted(
                [s for s in info["cxr_series"] if int(s.get("ImageCount", 0)) >= 2],
                key=lambda s: (0 if s.get("Modality") == "DX" else 1, -int(s.get("ImageCount", 0))),
            )
            cxr_uid = cxr_candidates[0]["SeriesInstanceUID"]
            sops = _fetch_json(f"{TCIA_BASE}/getSOPInstanceUIDs?SeriesInstanceUID={cxr_uid}")
            staged_views = []
            for v_idx, item in enumerate(sops, 1):
                sop = item["SOPInstanceUID"]
                tmp_dcm = args.cache_dir / "lidc_dx" / pid / f"{sop}.dcm"
                if not tmp_dcm.exists():
                    tmp_dcm.parent.mkdir(parents=True, exist_ok=True)
                    urllib.request.urlretrieve(
                        f"{TCIA_BASE}/getSingleImage?SeriesInstanceUID={cxr_uid}&SOPInstanceUID={sop}", tmp_dcm
                    )
                dst = case_dir / "study" / f"view_{v_idx:02d}.dcm"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tmp_dcm, dst)
                staged_views.append({"sop_uid": sop, "staged_rel_path": str(dst.relative_to(case_dir)).replace("\\", "/")})

            ct_gt = _verify_lidc_ct_ground_truth(pid, info["nodules_list32"], args.cache_dir, gt_ct_dir)
            manifest["cases"][case_id] = {
                "category": category,
                "domain": "human",
                "source": "LIDC-IDRI (TCIA)",
                "source_patient_id": pid,
                "diagnosis_code": info["diagnosis_code"],
                "diagnosis_method": info["diagnosis_method"],
                "primary_site_note": info["primary_site_note"],
                "cxr_series_uid": cxr_uid,
                "views": staged_views,
                "ct_ground_truth": ct_gt,
            }
        print(f"   Staged {case_id} ({category})")

    (batch_gt_dir / "ground_truth.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (batch_gt_dir / "blind_cases.txt").write_text("\n".join(blind_paths) + "\n", encoding="utf-8")
    print(f"4/4 Done! Ground truth saved to {batch_gt_dir / 'ground_truth.json'}")
    print("Blind study paths (safe to pass to reviewer subagents):")
    for p in blind_paths:
        print("  ", p)


if __name__ == "__main__":
    main()
