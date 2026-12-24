import csv
import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.verify_preprocessing_queue import main, verify_queue


def write_queue(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def queue_row(subject_id: str = "A00000001") -> dict[str, str]:
    return {
        "subject_id": subject_id,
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


def test_verify_queue_finds_only_dicom_files_in_exact_selected_series(
    tmp_path: Path,
) -> None:
    write_zip(
        tmp_path / "rest.zip",
        [
            (
                "root/A00000001/Session_1/RSTpre_V01_R01_0011/image001.dcm",
                b"rest-1",
            ),
            (
                "root/A00000001/Session_1/RSTpre_V01_R01_0011/image002.dcm",
                b"rest-2",
            ),
            (
                "root/A00000001/Session_1/RSTpre_V01_R01_0011/derived.nii",
                b"ignore",
            ),
            (
                "root/A00000001/Session_1/RSTpre_V01_R01_00110/wrong.dcm",
                b"ignore",
            ),
        ],
    )
    write_zip(
        tmp_path / "t1.zip",
        [
            (
                "root/A00000001/Session_2/mprage_5e_0002/image001.dcm",
                b"t1",
            )
        ],
    )

    audit, summary = verify_queue([queue_row()], tmp_path)

    assert audit == [
        {
            "subject_id": "A00000001",
            "rest_dicom_files": 2,
            "rest_uncompressed_bytes": 12,
            "t1_dicom_files": 1,
            "t1_uncompressed_bytes": 2,
            "verification": "pass",
        }
    ]
    assert summary == {
        "archive_count": 2,
        "rest_dicom_files": 2,
        "selected_subjects": 1,
        "t1_dicom_files": 1,
        "total_uncompressed_bytes": 14,
        "verified_subjects": 1,
    }


def test_verify_queue_rejects_a_selected_series_without_dicom_files(
    tmp_path: Path,
) -> None:
    write_zip(
        tmp_path / "rest.zip",
        [
            (
                "root/A00000001/Session_1/RSTpre_V01_R01_0011/derived.nii",
                b"not-dicom",
            )
        ],
    )
    write_zip(
        tmp_path / "t1.zip",
        [
            (
                "root/A00000001/Session_2/mprage_5e_0002/image001.dcm",
                b"t1",
            )
        ],
    )

    with pytest.raises(ValueError, match="A00000001 rest series has no DICOM files"):
        verify_queue([queue_row()], tmp_path)


def test_main_writes_archive_audit_and_summary(tmp_path: Path) -> None:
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
                "root/A00000001/Session_2/mprage_5e_0002/image001.dcm",
                b"t1",
            )
        ],
    )
    queue_csv = tmp_path / "queue.csv"
    audit_csv = tmp_path / "audit.csv"
    summary_json = tmp_path / "summary.json"
    write_queue(queue_csv, [queue_row()])

    main(queue_csv, tmp_path, audit_csv, summary_json)

    with audit_csv.open(newline="", encoding="utf-8") as stream:
        audit = list(csv.DictReader(stream))
    summary = json.loads(summary_json.read_text(encoding="utf-8"))

    assert audit[0]["verification"] == "pass"
    assert audit[0]["rest_dicom_files"] == "1"
    assert audit[0]["t1_dicom_files"] == "1"
    assert summary["verified_subjects"] == 1
