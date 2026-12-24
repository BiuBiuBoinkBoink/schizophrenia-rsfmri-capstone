from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.extract_preprocessing_queue import extract_queue


def queue_row() -> dict[str, str]:
    return {
        "subject_id": "A00000001",
        "diagnosis": "healthy_control",
        "rest_archive": "rest.zip",
        "rest_session": "Session_1",
        "rest_series": "RSTpre_V01_R01_0011",
        "t1_archive": "t1.zip",
        "t1_session": "Session_2",
        "t1_series": "mprage_5e_0002",
    }


def write_zip(path: Path, members: list[tuple[str, bytes]]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members:
            archive.writestr(name, content)


def prepare_archives(root: Path) -> None:
    write_zip(
        root / "rest.zip",
        [
            (
                "root/A00000001/Session_1/RSTpre_V01_R01_0011/image001.dcm",
                b"rest-dicom",
            ),
            (
                "root/A00000001/Session_1/RSTpre_V01_R01_0011/derived.nii",
                b"ignore-nifti",
            ),
        ],
    )
    write_zip(
        root / "t1.zip",
        [
            (
                "root/A00000001/Session_2/mprage_5e_0002/image001.dcm",
                b"t1-dicom",
            ),
            (
                "root/A00000001/Session_3/mprage_5e_0002/wrong-session.dcm",
                b"ignore-session",
            ),
        ],
    )


def test_extract_queue_writes_only_selected_dicom_files(tmp_path: Path) -> None:
    prepare_archives(tmp_path)
    output_root = tmp_path / "cohort" / "dicom"

    summary = extract_queue([queue_row()], tmp_path, output_root)

    rest_output = (
        output_root
        / "sub-A00000001"
        / "ses-01"
        / "rest"
        / "image001.dcm"
    )
    t1_output = (
        output_root
        / "sub-A00000001"
        / "ses-02"
        / "t1"
        / "image001.dcm"
    )
    assert rest_output.read_bytes() == b"rest-dicom"
    assert t1_output.read_bytes() == b"t1-dicom"
    assert sorted(path.name for path in output_root.rglob("*.*")) == [
        "image001.dcm",
        "image001.dcm",
    ]
    assert summary == {
        "archive_count": 2,
        "extracted_bytes": 18,
        "extracted_files": 2,
        "selected_subjects": 1,
        "skipped_existing_files": 0,
        "verified_dicom_files": 2,
    }


def test_extract_queue_resumes_by_crc_checking_existing_files(tmp_path: Path) -> None:
    prepare_archives(tmp_path)
    output_root = tmp_path / "cohort" / "dicom"
    extract_queue([queue_row()], tmp_path, output_root)

    summary = extract_queue([queue_row()], tmp_path, output_root)

    assert summary["extracted_files"] == 0
    assert summary["skipped_existing_files"] == 2
    assert summary["verified_dicom_files"] == 2


def test_extract_queue_rejects_corrupt_existing_file(tmp_path: Path) -> None:
    prepare_archives(tmp_path)
    output_root = tmp_path / "cohort" / "dicom"
    bad_output = (
        output_root
        / "sub-A00000001"
        / "ses-01"
        / "rest"
        / "image001.dcm"
    )
    bad_output.parent.mkdir(parents=True)
    bad_output.write_bytes(b"xxxxxxxxxx")

    with pytest.raises(ValueError, match="Existing file failed CRC check"):
        extract_queue([queue_row()], tmp_path, output_root)


def test_extract_queue_keeps_rms_t1_separate_from_original_t1(tmp_path: Path) -> None:
    write_zip(
        tmp_path / "rest.zip",
        [
            (
                "root/A00000001/Session_1/RSTpre_V01_R01_0011/image001.dcm",
                b"rest",
            )
        ],
    )
    write_zip(
        tmp_path / "t1.zip",
        [
            (
                "root/A00000001/Session_2/mprage_5e_RMS_0003/image001.dcm",
                b"rms-t1",
            )
        ],
    )
    row = queue_row()
    row["t1_series"] = "mprage_5e_RMS_0003"
    output_root = tmp_path / "cohort" / "dicom"

    extract_queue([row], tmp_path, output_root)

    assert (
        output_root
        / "sub-A00000001"
        / "ses-02"
        / "t1-rms"
        / "image001.dcm"
    ).read_bytes() == b"rms-t1"
