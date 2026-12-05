from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid


def make_synthetic_dcm(
    path: Path,
    pixels: np.ndarray,
    *,
    photometric: str = "MONOCHROME2",
    pixel_spacing: tuple[float, float] | None = None,
    imager_spacing: tuple[float, float] | None = (0.139, 0.139),
    view_desc: str = "U_WHOLE_BODY_VD",
) -> Path:
    """Create a valid Explicit VR Little Endian 16-bit synthetic DICOM file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(pixels, dtype=np.uint16)

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "DX"
    ds.SeriesDescription = view_desc
    ds.PatientName = "Boos^Tootsie"
    ds.PatientID = "UVC_137076"
    ds.PatientBirthDate = "20100613"
    ds.PatientSex = "F"
    ds.PatientWeight = "14.881"
    ds.PatientSpeciesDescription = "Canine"
    ds.StudyDate = "20261205"
    ds.KVP = "80"

    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleIntercept = "0"
    ds.RescaleSlope = "1"
    ds.WindowCenter = "32768"
    ds.WindowWidth = "32768"

    if pixel_spacing is not None:
        ds.PixelSpacing = [str(pixel_spacing[0]), str(pixel_spacing[1])]
    if imager_spacing is not None:
        ds.ImagerPixelSpacing = [str(imager_spacing[0]), str(imager_spacing[1])]

    ds.PixelData = arr.tobytes()
    pydicom.dcmwrite(path, ds, enforce_file_format=True)
    return path
