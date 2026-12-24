import csv
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lock_motion_policy import lock_motion_policy, select_motion_cohort


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_select_motion_cohort_uses_only_the_named_policy() -> None:
    rows = [
        {
            "subject_id": "A00000001",
            "diagnosis": "healthy_control",
            "processing_status": "complete",
            "pilot_3mm_status": "PASS",
            "pilot_3mm_exclusion_reasons": "",
            "chapter3_status": "FAIL",
            "chapter3_exclusion_reasons": "mean_fd_above_0.20_mm",
        },
        {
            "subject_id": "A00000002",
            "diagnosis": "schizophrenia",
            "processing_status": "complete",
            "pilot_3mm_status": "FAIL",
            "pilot_3mm_exclusion_reasons": "max_translation_above_3_mm",
            "chapter3_status": "FAIL",
            "chapter3_exclusion_reasons": "max_translation_above_2_mm",
        },
    ]

    retained, excluded = select_motion_cohort(rows, "pilot_3mm")

    assert [row["subject_id"] for row in retained] == ["A00000001"]
    assert retained[0]["cohort_decision"] == "retain"
    assert retained[0]["selected_motion_policy"] == "pilot_3mm"
    assert [row["subject_id"] for row in excluded] == ["A00000002"]
    assert excluded[0]["cohort_decision"] == "exclude"
    assert excluded[0]["selected_exclusion_reasons"] == (
        "max_translation_above_3_mm"
    )


def test_lock_motion_policy_writes_reversible_checkpoint(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.csv"
    rows = [
        {
            "subject_id": "A00000001",
            "diagnosis": "healthy_control",
            "processing_status": "complete",
            "pilot_3mm_status": "PASS",
            "pilot_3mm_exclusion_reasons": "",
            "chapter3_status": "FAIL",
            "chapter3_exclusion_reasons": "mean_fd_above_0.20_mm",
        },
        {
            "subject_id": "A00000002",
            "diagnosis": "schizophrenia",
            "processing_status": "complete",
            "pilot_3mm_status": "FAIL",
            "pilot_3mm_exclusion_reasons": "max_translation_above_3_mm",
            "chapter3_status": "FAIL",
            "chapter3_exclusion_reasons": "max_translation_above_2_mm",
        },
        {
            "subject_id": "A00000003",
            "diagnosis": "schizophrenia",
            "processing_status": "complete",
            "pilot_3mm_status": "PASS",
            "pilot_3mm_exclusion_reasons": "",
            "chapter3_status": "PASS",
            "chapter3_exclusion_reasons": "",
        },
    ]
    with audit_path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    retained_path = tmp_path / "retained.csv"
    excluded_path = tmp_path / "excluded.csv"
    checkpoint_path = tmp_path / "checkpoint.json"

    lock_motion_policy(
        audit_path=audit_path,
        retained_path=retained_path,
        excluded_path=excluded_path,
        checkpoint_path=checkpoint_path,
        policy="pilot_3mm",
        policy_status="provisional_supervisor_approval_pending",
        checkpoint_id="provisional-3mm-2026-10-24",
        decision_date="2026-10-24",
    )

    with retained_path.open(newline="", encoding="ascii") as stream:
        retained = list(csv.DictReader(stream))
    checkpoint = json.loads(checkpoint_path.read_text(encoding="ascii"))

    assert [row["subject_id"] for row in retained] == [
        "A00000001",
        "A00000003",
    ]
    assert checkpoint["checkpoint_id"] == "provisional-3mm-2026-10-24"
    assert checkpoint["policy_status"] == (
        "provisional_supervisor_approval_pending"
    )
    assert checkpoint["retained_subjects"] == 2
    assert checkpoint["excluded_subjects"] == 1
    assert checkpoint["retained_by_diagnosis"] == {
        "healthy_control": 1,
        "schizophrenia": 1,
    }
    assert len(checkpoint["source_audit_sha256"]) == 64
    assert len(checkpoint["retained_manifest_sha256"]) == 64
    assert len(checkpoint["excluded_manifest_sha256"]) == 64


def test_project_checkpoint_records_supervisor_approved_primary_policy() -> None:
    checkpoint = json.loads(
        (PROJECT_ROOT / "metadata" / "motion_policy_checkpoint_2026-10-24.json")
        .read_text(encoding="ascii")
    )

    assert checkpoint["policy_status"] == "approved"
    assert checkpoint["approval_date"] == "2026-11-18"
    assert checkpoint["retained_subjects"] == 98
    assert checkpoint["retained_by_diagnosis"] == {
        "healthy_control": 54,
        "schizophrenia": 44,
    }
    assert checkpoint["sensitivity_analysis"] == {
        "policy": "chapter3_compound",
        "retained_subjects": 28,
        "train_subjects": 17,
        "validation_subjects": 6,
        "test_subjects": 5,
        "test_healthy_control": 4,
        "test_schizophrenia": 1,
        "interpretation": "exploratory",
    }
