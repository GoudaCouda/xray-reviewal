from __future__ import annotations

import numpy as np
import pytest

from conftest import make_synthetic_dcm
from xray_review.dicom_io import discover_study, load_dicom_view


def test_load_dicom_view_caches_and_never_touches_source(tmp_path):
    arr = np.linspace(1000, 50000, 120 * 160, dtype=np.uint16).reshape(120, 160)
    dcm = make_synthetic_dcm(tmp_path / "study" / "v1.dcm", arr)
    before_bytes = dcm.read_bytes()
    cache_dir = tmp_path / ".xray_cache"

    loaded1 = load_dicom_view(dcm, cache_dir=cache_dir)
    assert loaded1.pixels.shape == (120, 160)
    assert loaded1.meta.width == 160 and loaded1.meta.height == 120
    assert loaded1.meta.spacing.source == "ImagerPixelSpacing"
    assert loaded1.meta.spacing.row_mm == pytest.approx(0.139)
    assert "magnification" in (loaded1.meta.spacing.magnification_caveat or "").lower()
    assert any(cache_dir.glob("*.npy"))
    assert dcm.read_bytes() == before_bytes

    loaded2 = load_dicom_view(dcm, cache_dir=cache_dir)
    np.testing.assert_allclose(loaded1.pixels, loaded2.pixels)


def test_monochrome1_normalized_to_bright_bone(tmp_path):
    # In MONOCHROME1, low raw values = dense bone; loader must invert so bone has higher standardized intensity
    raw = np.array([[100, 40000]], dtype=np.uint16)
    dcm = make_synthetic_dcm(tmp_path / "m1.dcm", raw, photometric="MONOCHROME1")
    loaded = load_dicom_view(dcm, cache_dir=tmp_path / "cache")
    assert loaded.pixels[0, 0] > loaded.pixels[0, 1]
    # Header WindowCenter was 32768 in [100..40000]; inverted WC = (100+40000) - 32768 = 7332
    assert loaded.meta.window_center == pytest.approx(7332.0)


def test_rgb_secondary_capture_dicom_converted_to_2d_luminance(tmp_path):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    path = tmp_path / "rgb_sc.dcm"
    rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    rgb[:, :30, 0] = 200
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    fm.ImplementationClassUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=fm, preamble=b"\x00" * 128)
    ds.SOPClassUID = fm.MediaStorageSOPClassUID
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality = "OT"
    ds.Rows, ds.Columns = 40, 60
    ds.SamplesPerPixel = 3
    ds.PhotometricInterpretation = "RGB"
    ds.PlanarConfiguration = 0
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = rgb.tobytes()
    pydicom.dcmwrite(path, ds, enforce_file_format=True)

    loaded = load_dicom_view(path, cache_dir=tmp_path / "cache")
    assert loaded.pixels.shape == (40, 60)
    assert loaded.pixels[10, 10] > loaded.pixels[10, 50]


def test_load_dicom_view_extracts_breed(tmp_path):
    import pydicom

    arr = np.full((32, 32), 20000, dtype=np.uint16)
    dcm = make_synthetic_dcm(tmp_path / "pug.dcm", arr)
    ds = pydicom.dcmread(dcm)
    ds.PatientBreedDescription = "Pug"
    pydicom.dcmwrite(dcm, ds, enforce_file_format=True)

    loaded = load_dicom_view(dcm, cache_dir=tmp_path / "cache")
    assert loaded.meta.breed == "Pug"


def test_discover_study_finds_parent_and_study_charts(tmp_path):
    patient_dir = tmp_path / "xrays" / "Tootsie"
    study_dir = patient_dir / "20261205"
    make_synthetic_dcm(study_dir / "a.dcm", np.zeros((32, 32), dtype=np.uint16))
    (patient_dir / "chart").mkdir(parents=True)
    chart_pdf = patient_dir / "chart" / "labs.pdf"
    chart_pdf.write_bytes(b"%PDF-1.4")
    dcms, charts = discover_study(study_dir)
    assert len(dcms) == 1
    assert chart_pdf in charts
