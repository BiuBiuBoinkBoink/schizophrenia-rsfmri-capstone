import csv
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_preprocessing_queue import (
    build_queue,
    main,
    select_series_pair,
)


def eligible_row(
    subject_id: str,
    diagnosis: str,
    rest_series: str,
    t1_series: str,
) -> dict[str, str]:
    return {
        "subject_id": subject_id,
        "diagnosis": diagnosis,
        "eligibility": "eligible",
        "rest_series": rest_series,
        "t1_series": t1_series,
    }


def test_select_pair_prefers_earliest_same_session() -> None:
    selection = select_series_pair(
        "rest2.zip:Session_2:RSTpre_V01_R01_0014;"
        "rest4.zip:Session_4:RSTpre_V01_R01_0012",
        "t1s2.zip:Session_2:mprage_5e_0003;"
        "t1s3.zip:Session_3:mprage_5e_0009;"
        "t1s4.zip:Session_4:mprage_5e_0003",
    )

    assert selection.rest.archive == "rest2.zip"
    assert selection.rest.session == "Session_2"
    assert selection.t1.archive == "t1s2.zip"
    assert selection.t1.session == "Session_2"
    assert selection.same_session is True
    assert selection.session_gap == 0


def test_select_pair_uses_nearest_sessions_with_stable_tie_breaking() -> None:
    selection = select_series_pair(
        "rest.zip:Session_3:RSTpre_V01_R01_0013",
        "t1.zip:Session_1:mprage_5e_0002;"
        "t1.zip:Session_5:mprage_5e_0003",
    )

    assert selection.rest.session == "Session_3"
    assert selection.t1.session == "Session_1"
    assert selection.same_session is False
    assert selection.session_gap == 2


def test_build_queue_rejects_duplicate_eligible_subjects() -> None:
    rows = [
        eligible_row(
            "A00000001",
            "healthy_control",
            "rest.zip:Session_1:RSTpre_V01_R01_0013",
            "t1.zip:Session_1:mprage_5e_0003",
        ),
        eligible_row(
            "A00000001",
            "healthy_control",
            "rest.zip:Session_1:RSTpre_V01_R01_0013",
            "t1.zip:Session_1:mprage_5e_0003",
        ),
    ]

    with pytest.raises(ValueError, match="Duplicate eligible subject ID A00000001"):
        build_queue(rows)


def test_build_queue_selects_only_outside_target_binary_complete_subjects() -> None:
    original = {
        **eligible_row(
            "A00000001",
            "healthy_control",
            "rest.zip:Session_1:RSTpre_V01_R01_0013",
            "t1.zip:Session_1:mprage_5e_RMS_0003",
        ),
        "in_target_cohort": "yes",
        "download_status": "downloaded",
        "has_resting_state": "yes",
        "has_t1": "yes",
    }
    additional = {
        **eligible_row(
            "A00000002",
            "schizophrenia",
            "rest.zip:Session_2:RSTpre_V01_R01_0013",
            "t1.zip:Session_2:mprage_5e_RMS_0004",
        ),
        "eligibility": "exclude",
        "in_target_cohort": "no",
        "download_status": "downloaded",
        "has_resting_state": "yes",
        "has_t1": "yes",
    }
    unsupported = {
        **additional,
        "subject_id": "A00000003",
        "diagnosis": "bipolar",
    }
    incomplete = {
        **additional,
        "subject_id": "A00000004",
        "diagnosis": "healthy_control",
        "has_resting_state": "no",
    }

    queue = build_queue(
        [original, additional, unsupported, incomplete],
        scope="outside_target_binary_complete",
    )

    assert [row["subject_id"] for row in queue] == ["A00000002"]
    assert queue[0]["diagnosis"] == "schizophrenia"
    assert queue[0]["same_session"] == "yes"


def test_main_writes_deterministic_queue_and_summary(tmp_path: Path) -> None:
    manifest_csv = tmp_path / "subjects.csv"
    queue_csv = tmp_path / "preprocessing_queue.csv"
    summary_json = tmp_path / "preprocessing_queue_summary.json"
    rows = [
        eligible_row(
            "A00000002",
            "schizophrenia",
            "rest.zip:Session_2:RSTpre_V01_R01_0013",
            "t1.zip:Session_1:mprage_5e_0002;"
            "t1.zip:Session_2:mprage_5e_0003",
        ),
        eligible_row(
            "A00000001",
            "healthy_control",
            "rest.zip:Session_3:RSTpre_V01_R01_0013",
            "t1.zip:Session_1:mprage_5e_0002",
        ),
        {
            **eligible_row(
                "A00000003",
                "bipolar",
                "rest.zip:Session_1:RSTpre_V01_R01_0013",
                "t1.zip:Session_1:mprage_5e_0003",
            ),
            "eligibility": "exclude",
        },
    ]
    with manifest_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    main(manifest_csv, queue_csv, summary_json)

    with queue_csv.open(newline="", encoding="utf-8") as stream:
        queue = list(csv.DictReader(stream))
    summary = json.loads(summary_json.read_text(encoding="utf-8"))

    assert [row["subject_id"] for row in queue] == ["A00000001", "A00000002"]
    assert queue[0]["same_session"] == "no"
    assert queue[0]["session_gap"] == "2"
    assert queue[1]["same_session"] == "yes"
    assert queue[1]["rest_session"] == "Session_2"
    assert queue[1]["t1_session"] == "Session_2"
    assert summary == {
        "by_diagnosis": {"healthy_control": 1, "schizophrenia": 1},
        "cross_session_pairs": 1,
        "same_session_pairs": 1,
        "selected_subjects": 2,
    }
