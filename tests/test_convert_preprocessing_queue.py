import json
import gzip
from pathlib import Path
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.convert_preprocessing_queue import (
    build_conversion_jobs,
    validate_conversion_output,
)


def queue_row() -> dict[str, str]:
    return {
        "subject_id": "A00000001",
        "diagnosis": "healthy_control",
        "rest_archive": "rest.zip",
        "rest_session": "Session_1",
        "rest_series": "RSTpre_V01_R01_0011",
        "t1_archive": "t1.zip",
        "t1_session": "Session_2",
        "t1_series": "mprage_5e_RMS_0003",
    }


def test_build_conversion_jobs_uses_separate_rest_and_rms_t1_folders(
    tmp_path: Path,
) -> None:
    dicom_root = tmp_path / "dicom"
    nifti_root = tmp_path / "nifti"
    rest_input = dicom_root / "sub-A00000001" / "ses-01" / "rest"
    t1_input = dicom_root / "sub-A00000001" / "ses-02" / "t1-rms"
    rest_input.mkdir(parents=True)
    t1_input.mkdir(parents=True)

    jobs = build_conversion_jobs([queue_row()], dicom_root, nifti_root)

    assert len(jobs) == 2
    rest_job, t1_job = jobs
    assert rest_job.input_dir == rest_input
    assert rest_job.output_nii == (
        nifti_root
        / "sub-A00000001"
        / "ses-01"
        / "func"
        / "sub-A00000001_ses-01_task-rest_bold.nii.gz"
    )
    assert t1_job.input_dir == t1_input
    assert t1_job.output_nii == (
        nifti_root
        / "sub-A00000001"
        / "ses-02"
        / "anat"
        / "sub-A00000001_ses-02_T1w.nii.gz"
    )


def write_nifti_and_json(
    nii_path: Path,
    shape: tuple[int, ...],
    zooms: tuple[float, ...],
) -> None:
    nii_path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    dimensions = [len(shape), *shape]
    dimensions.extend([1] * (8 - len(dimensions)))
    struct.pack_into("<8h", header, 40, *dimensions)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    pixel_dimensions = [1.0, *zooms]
    pixel_dimensions.extend([1.0] * (8 - len(pixel_dimensions)))
    struct.pack_into("<8f", header, 76, *pixel_dimensions)
    struct.pack_into("<f", header, 108, 352.0)
    header[344:348] = b"n+1\x00"
    with gzip.open(nii_path, "wb") as stream:
        stream.write(header)
        stream.write(b"\x00\x00\x00\x00")
    json_path = Path(str(nii_path).removesuffix(".nii.gz") + ".json")
    json_path.write_text(json.dumps({"ConversionSoftware": "dcm2niix"}), encoding="utf-8")


def test_validate_conversion_output_records_expected_rest_geometry(
    tmp_path: Path,
) -> None:
    dicom_root = tmp_path / "dicom"
    nifti_root = tmp_path / "nifti"
    (dicom_root / "sub-A00000001" / "ses-01" / "rest").mkdir(parents=True)
    (dicom_root / "sub-A00000001" / "ses-02" / "t1-rms").mkdir(parents=True)
    rest_job = build_conversion_jobs([queue_row()], dicom_root, nifti_root)[0]
    write_nifti_and_json(rest_job.output_nii, (64, 64, 33, 150), (3.75, 3.75, 4.55, 2.0))

    audit = validate_conversion_output(rest_job)

    assert audit["shape"] == "64x64x33x150"
    assert audit["volumes"] == 150
    assert audit["tr_seconds"] == pytest.approx(2.0)
    assert audit["protocol_flag"] == ""
    assert audit["status"] == "pass"


def test_validate_conversion_output_flags_short_rest_scan(tmp_path: Path) -> None:
    dicom_root = tmp_path / "dicom"
    nifti_root = tmp_path / "nifti"
    (dicom_root / "sub-A00000001" / "ses-01" / "rest").mkdir(parents=True)
    (dicom_root / "sub-A00000001" / "ses-02" / "t1-rms").mkdir(parents=True)
    rest_job = build_conversion_jobs([queue_row()], dicom_root, nifti_root)[0]
    write_nifti_and_json(rest_job.output_nii, (64, 64, 33, 116), (3.75, 3.75, 4.55, 2.0))

    audit = validate_conversion_output(rest_job)

    assert audit["status"] == "review"
    assert audit["protocol_flag"] == "unexpected_rest_volume_count"


def test_validate_conversion_output_flags_secondary_dcm2niix_outputs(
    tmp_path: Path,
) -> None:
    dicom_root = tmp_path / "dicom"
    nifti_root = tmp_path / "nifti"
    (dicom_root / "sub-A00000001" / "ses-01" / "rest").mkdir(parents=True)
    (dicom_root / "sub-A00000001" / "ses-02" / "t1-rms").mkdir(parents=True)
    t1_job = build_conversion_jobs([queue_row()], dicom_root, nifti_root)[1]
    write_nifti_and_json(t1_job.output_nii, (256, 256, 191), (1.0, 1.0, 1.0))
    secondary = t1_job.output_dir / f"{t1_job.output_stem}_Eq_1.nii.gz"
    write_nifti_and_json(secondary, (256, 256, 193), (1.0, 1.0, 0.994792))

    audit = validate_conversion_output(t1_job)

    assert audit["status"] == "review"
    assert audit["protocol_flag"] == (
        "unexpected_t1_shape;secondary_conversion_output"
    )
    assert audit["secondary_outputs"] == secondary.name


def test_validate_conversion_output_rejects_wrong_modality_rank(
    tmp_path: Path,
) -> None:
    dicom_root = tmp_path / "dicom"
    nifti_root = tmp_path / "nifti"
    (dicom_root / "sub-A00000001" / "ses-01" / "rest").mkdir(parents=True)
    (dicom_root / "sub-A00000001" / "ses-02" / "t1-rms").mkdir(parents=True)
    rest_job = build_conversion_jobs([queue_row()], dicom_root, nifti_root)[0]
    write_nifti_and_json(rest_job.output_nii, (64, 64, 33), (3.75, 3.75, 4.55))

    with pytest.raises(ValueError, match="rest output must be 4D"):
        validate_conversion_output(rest_job)
