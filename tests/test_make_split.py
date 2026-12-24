import csv
import json
from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.make_split import make_split, verify_locked_split, write_split_outputs


def cohort_rows() -> list[dict[str, str]]:
    rows = []
    for index in range(54):
        subject = f"HC{index:03d}"
        rows.append(
            {
                "subject_id": subject,
                "diagnosis": "healthy_control",
                "zalff_path": f"/data/{subject}.nii",
            }
        )
    for index in range(44):
        subject = f"SCZ{index:03d}"
        rows.append(
            {
                "subject_id": subject,
                "diagnosis": "schizophrenia",
                "zalff_path": f"/data/{subject}.nii",
            }
        )
    return rows


def test_make_split_is_deterministic_complete_unique_and_stratified() -> None:
    first = make_split(cohort_rows(), seed=42)
    second = make_split(reversed(cohort_rows()), seed=42)

    assert first == second
    assert len(first) == 98
    assert len({row["subject_id"] for row in first}) == 98
    counts = {
        split: sum(row["split"] == split for row in first)
        for split in ("train", "validation", "test")
    }
    assert counts == {"train": 68, "validation": 15, "test": 15}

    expected_hc_fraction = 54 / 98
    for split, total in counts.items():
        healthy = sum(
            row["split"] == split and row["diagnosis"] == "healthy_control"
            for row in first
        )
        assert abs(healthy / total - expected_hc_fraction) <= 0.10


def test_make_split_rejects_duplicate_subjects() -> None:
    rows = cohort_rows()
    rows.append(dict(rows[0]))

    with pytest.raises(ValueError, match="Duplicate subject ID HC000"):
        make_split(rows, seed=42)


def test_write_outputs_locks_split_and_blinds_test_labels(tmp_path: Path) -> None:
    source_manifest = tmp_path / "manifest.csv"
    with source_manifest.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["subject_id", "diagnosis", "zalff_path"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(cohort_rows())

    split_csv = tmp_path / "split.csv"
    lock_json = tmp_path / "split.lock.json"
    tuning_csv = tmp_path / "tuning.csv"
    blinded_csv = tmp_path / "test_blinded.csv"
    write_split_outputs(
        make_split(cohort_rows(), seed=42),
        source_manifest,
        split_csv,
        lock_json,
        tuning_csv,
        blinded_csv,
        seed=42,
    )

    verify_locked_split(split_csv, lock_json)
    lock = json.loads(lock_json.read_text(encoding="ascii"))
    assert lock["seed"] == 42
    assert lock["subjects"] == 98

    with tuning_csv.open(newline="", encoding="ascii") as stream:
        tuning = list(csv.DictReader(stream))
    assert len(tuning) == 83
    assert {row["split"] for row in tuning} == {"train", "validation"}
    assert all(row["diagnosis"] for row in tuning)

    with blinded_csv.open(newline="", encoding="ascii") as stream:
        blinded_reader = csv.DictReader(stream)
        blinded = list(blinded_reader)
    assert blinded_reader.fieldnames == ["subject_id", "split", "zalff_path"]
    assert len(blinded) == 15
    assert {row["split"] for row in blinded} == {"test"}

    split_csv.write_text(split_csv.read_text(encoding="ascii") + "tampered\n", encoding="ascii")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_locked_split(split_csv, lock_json)
