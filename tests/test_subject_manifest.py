import csv
import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scripts.build_subject_manifest as subject_manifest
from scripts.build_subject_manifest import (
    build_manifest,
    inventory_mri_archives,
    load_cobre_diagnoses,
    main,
    summarise_manifest,
)


def write_assessment_zip(path: Path, rows: list[tuple[str, str, str]]) -> None:
    header = ["Anonymized ID", "Subject Type", "Sub Study Label"]
    codes = ["subjectid", "subject_type", "sub_study_label"]
    lines = [header, codes, *rows]
    content = "\n".join(",".join(row) for row in lines) + "\n"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("1139_Demographics_20260813.csv", content)


def write_mri_zip(path: Path, entries: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for entry in entries:
            archive.writestr(entry, b"test")


def test_diagnosis_loader_accepts_consistent_repeated_visits(tmp_path: Path) -> None:
    assessment_zip = tmp_path / "assessment_data.zip"
    write_assessment_zip(
        assessment_zip,
        [
            ("A00000001", "Control", "COBRE"),
            ("A00000001", "Control", "COBRE"),
            ("A00000002", "Schizophrenia", "COBRE"),
            ("A00000003", "Control", "Other Study"),
        ],
    )

    diagnoses = load_cobre_diagnoses(assessment_zip)

    assert diagnoses == {
        "A00000001": ("Control", "healthy_control"),
        "A00000002": ("Schizophrenia", "schizophrenia"),
    }


def test_diagnosis_loader_rejects_conflicting_labels(tmp_path: Path) -> None:
    assessment_zip = tmp_path / "assessment_data.zip"
    write_assessment_zip(
        assessment_zip,
        [
            ("A00000001", "Control", "COBRE"),
            ("A00000001", "Schizophrenia", "COBRE"),
        ],
    )

    with pytest.raises(ValueError, match="A00000001"):
        load_cobre_diagnoses(assessment_zip)


def test_target_subject_loader_reads_valid_unique_ids(tmp_path: Path) -> None:
    target_csv = tmp_path / "cobre_indi_match_list.csv"
    target_csv.write_text(
        "indi_id,subject_id\n9999001,A00000001\n9999002,A00000002\n",
        encoding="utf-8",
    )

    subject_ids = subject_manifest.load_target_subject_ids(target_csv)

    assert subject_ids == {"A00000001", "A00000002"}


def test_archive_inventory_merges_subjects_and_prefers_rms_t1(
    tmp_path: Path,
) -> None:
    first_zip = tmp_path / "scan_data001.zip"
    second_zip = tmp_path / "scan_data002.zip"
    write_mri_zip(
        first_zip,
        [
            "human/dicom/site/study/A00000001/Session_2/mprage_5e_0003/image.dcm",
            "human/dicom/site/study/A00000001/Session_2/mprage_5e_RMS_0004/image.dcm",
            "human/dicom/site/study/A00000002/Session_1/dti_35dir_0006/image.dcm",
        ],
    )
    write_mri_zip(
        second_zip,
        [
            "human/dicom/site/study/A00000001/Session_1/RSTpre_V01_R01_0011/image.dcm",
            "human/dicom/site/study/A00000002/Session_1/mprage_5e_RMS_0003/image.dcm",
        ],
    )

    inventory = inventory_mri_archives([first_zip, second_zip])

    assert inventory["A00000001"].rest_series == (
        "scan_data002.zip:Session_1:RSTpre_V01_R01_0011",
    )
    assert inventory["A00000001"].t1_series == (
        "scan_data001.zip:Session_2:mprage_5e_RMS_0004",
    )
    assert inventory["A00000001"].source_archives == (
        "scan_data001.zip",
        "scan_data002.zip",
    )
    assert inventory["A00000002"].rest_series == ()
    assert inventory["A00000002"].t1_series == (
        "scan_data002.zip:Session_1:mprage_5e_RMS_0003",
    )


def test_manifest_requires_supported_diagnosis_and_both_modalities() -> None:
    diagnoses = {
        "A00000001": ("Control", "healthy_control"),
        "A00000002": ("Schizophrenia", "schizophrenia"),
        "A00000003": ("Bipolar", "bipolar"),
    }
    inventory = {
        "A00000001": make_inventory(
            rest=("scan.zip:Session_1:RSTpre_V01_R01_0011",),
            t1=("scan.zip:Session_2:mprage_5e_0003",),
        ),
        "A00000002": make_inventory(
            t1=("scan.zip:Session_1:mprage_5e_0003",),
        ),
        "A00000003": make_inventory(
            rest=("scan.zip:Session_1:RSTpre_V01_R01_0011",),
            t1=("scan.zip:Session_1:mprage_5e_0003",),
        ),
    }

    rows = build_manifest(diagnoses, inventory)
    by_id = {row["subject_id"]: row for row in rows}

    assert by_id["A00000001"]["eligibility"] == "eligible"
    assert by_id["A00000001"]["exclusion_reason"] == ""
    assert by_id["A00000002"]["eligibility"] == "exclude"
    assert by_id["A00000002"]["exclusion_reason"] == "missing_resting_state"
    assert by_id["A00000003"]["eligibility"] == "exclude"
    assert by_id["A00000003"]["exclusion_reason"] == "unsupported_diagnosis"


def test_manifest_limits_eligibility_to_target_cohort_and_keeps_missing_ids() -> None:
    diagnoses = {
        "A00000001": ("Control", "healthy_control"),
        "A00000002": ("Schizophrenia", "schizophrenia"),
    }
    inventory = {
        "A00000001": make_inventory(
            rest=("scan.zip:Session_1:RSTpre_V01_R01_0011",),
            t1=("scan.zip:Session_2:mprage_5e_0003",),
        ),
        "A00000002": make_inventory(
            rest=("scan.zip:Session_1:RSTpre_V01_R01_0011",),
            t1=("scan.zip:Session_2:mprage_5e_0003",),
        ),
    }

    rows = build_manifest(
        diagnoses,
        inventory,
        target_subject_ids={"A00000001", "A00000003"},
    )
    by_id = {row["subject_id"]: row for row in rows}

    assert by_id["A00000001"]["in_target_cohort"] == "yes"
    assert by_id["A00000001"]["eligibility"] == "eligible"
    assert by_id["A00000002"]["in_target_cohort"] == "no"
    assert by_id["A00000002"]["exclusion_reason"] == "outside_target_cohort"
    assert by_id["A00000003"]["in_target_cohort"] == "yes"
    assert by_id["A00000003"]["exclusion_reason"] == (
        "missing_diagnosis;not_downloaded"
    )
    summary = summarise_manifest(rows)
    assert summary["binary_modality_complete_subjects"] == 2
    assert summary["eligible_subjects"] == 1
    assert summary["target_cohort_subjects"] == 2


def test_manifest_excludes_downloaded_subject_without_label() -> None:
    inventory = {
        "A00000001": make_inventory(
            t1=("scan.zip:Session_1:mprage_5e_RMS_0003",),
        )
    }

    rows = build_manifest({}, inventory)

    assert rows == [
        {
            "subject_id": "A00000001",
            "source_subject_type": "",
            "diagnosis": "missing",
            "in_target_cohort": "yes",
            "download_status": "downloaded",
            "has_resting_state": "no",
            "has_t1": "yes",
            "rest_series_count": 0,
            "t1_series_count": 1,
            "rest_series": "",
            "t1_series": "scan.zip:Session_1:mprage_5e_RMS_0003",
            "source_archives": "scan.zip",
            "eligibility": "exclude",
            "exclusion_reason": "missing_diagnosis;missing_resting_state",
        }
    ]
    summary = summarise_manifest(rows)
    assert summary["assessment_subjects"] == 0
    assert summary["manifest_subjects"] == 1
    assert summary["missing_diagnosis_subjects"] == 1


def test_cli_writes_deterministic_csv_and_summary(tmp_path: Path) -> None:
    assessment_zip = tmp_path / "assessment_data.zip"
    mri_dir = tmp_path / "mri"
    mri_dir.mkdir()
    output_csv = tmp_path / "subjects.csv"
    summary_json = tmp_path / "subject_manifest_summary.json"
    target_csv = tmp_path / "cobre_indi_match_list.csv"
    target_csv.write_text(
        "indi_id,subject_id\n9999001,A00000001\n",
        encoding="utf-8",
    )
    write_assessment_zip(
        assessment_zip,
        [
            ("A00000002", "Schizophrenia", "COBRE"),
            ("A00000001", "Control", "COBRE"),
        ],
    )
    write_mri_zip(
        mri_dir / "scan_data001.zip",
        [
            "human/dicom/site/study/A00000001/Session_1/RSTpre_V01_R01_0011/image.dcm",
            "human/dicom/site/study/A00000001/Session_2/mprage_5e_0003/image.dcm",
            "human/dicom/site/study/A00000002/Session_1/mprage_5e_0003/image.dcm",
        ],
    )

    main(
        assessment_zip,
        mri_dir,
        output_csv,
        summary_json,
        target_subjects_csv=target_csv,
    )

    with output_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert [row["subject_id"] for row in rows] == ["A00000001", "A00000002"]
    assert summary["downloaded_subjects"] == 2
    assert summary["eligible_subjects"] == 1
    assert summary["assessment_by_diagnosis"] == {
        "healthy_control": 1,
        "schizophrenia": 1,
    }
    assert summary["eligible_by_diagnosis"] == {"healthy_control": 1}
    assert summary["exclusion_reason_counts"] == {
        "missing_resting_state": 1,
        "outside_target_cohort": 1,
    }
    assert summary["subjects_not_downloaded"] == 0
    assert summary["target_cohort_subjects"] == 1


def make_inventory(*, rest: tuple[str, ...] = (), t1: tuple[str, ...] = ()):
    from scripts.build_subject_manifest import SubjectInventory

    return SubjectInventory(
        rest_series=rest,
        t1_series=t1,
        source_archives=("scan.zip",),
    )
