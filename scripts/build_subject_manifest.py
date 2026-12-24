"""Build a deterministic COBRE subject manifest from approved ZIP archives."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
from typing import Iterable, Mapping
import zipfile


SUBJECT_PATTERN = re.compile(
    r"(?:^|/)(A\d{8})/(Session_[^/]+)/([^/]+)(?:/|$)",
    re.IGNORECASE,
)
REST_PATTERN = re.compile(r"^RSTpre_V01_R01(?:_|$)", re.IGNORECASE)
ORIGINAL_T1_PATTERN = re.compile(r"^mprage_5e_\d+$", re.IGNORECASE)
RMS_T1_PATTERN = re.compile(r"^mprage_5e_RMS(?:_|$)", re.IGNORECASE)
SUPPORTED_DIAGNOSES = {"healthy_control", "schizophrenia"}

FIELDNAMES = [
    "subject_id",
    "source_subject_type",
    "diagnosis",
    "in_target_cohort",
    "download_status",
    "has_resting_state",
    "has_t1",
    "rest_series_count",
    "t1_series_count",
    "rest_series",
    "t1_series",
    "source_archives",
    "eligibility",
    "exclusion_reason",
]


@dataclass(frozen=True)
class SubjectInventory:
    rest_series: tuple[str, ...] = ()
    t1_series: tuple[str, ...] = ()
    source_archives: tuple[str, ...] = ()


def normalize_diagnosis(source_subject_type: str) -> str:
    value = source_subject_type.strip()
    if not value:
        raise ValueError("COBRE subject has a missing Subject Type")
    known = {
        "control": "healthy_control",
        "schizophrenia": "schizophrenia",
        "schizoaffective": "schizoaffective",
        "bipolar": "bipolar",
    }
    key = value.casefold()
    if key in known:
        return known[key]
    return re.sub(r"[^a-z0-9]+", "_", key).strip("_")


def load_cobre_diagnoses(
    assessment_zip: Path,
) -> dict[str, tuple[str, str]]:
    with zipfile.ZipFile(assessment_zip) as archive:
        candidates = [
            name
            for name in archive.namelist()
            if "_demographics_" in name.casefold() and name.casefold().endswith(".csv")
        ]
        if len(candidates) != 1:
            raise ValueError(
                "Expected exactly one demographics CSV in assessment archive; "
                f"found {len(candidates)}"
            )
        content = archive.read(candidates[0]).decode("utf-8-sig")

    reader = csv.reader(io.StringIO(content))
    try:
        headers = [value.strip() for value in next(reader)]
        next(reader)
    except StopIteration as error:
        raise ValueError("Demographics CSV is missing its two header rows") from error

    required = ["Anonymized ID", "Subject Type", "Sub Study Label"]
    missing = [name for name in required if name not in headers]
    if missing:
        raise ValueError("Demographics CSV is missing columns: " + ", ".join(missing))
    subject_index = headers.index("Anonymized ID")
    type_index = headers.index("Subject Type")
    study_index = headers.index("Sub Study Label")
    required_width = max(subject_index, type_index, study_index) + 1

    diagnoses: dict[str, tuple[str, str]] = {}
    for line_number, row in enumerate(reader, start=3):
        if len(row) < required_width:
            continue
        if row[study_index].strip().casefold() != "cobre":
            continue
        subject_id = row[subject_index].strip().upper()
        source_type = row[type_index].strip()
        if not subject_id:
            raise ValueError(f"Missing COBRE subject ID on demographics row {line_number}")
        if not re.fullmatch(r"A\d{8}", subject_id):
            raise ValueError(f"Invalid COBRE subject ID {subject_id!r} on row {line_number}")
        diagnosis = normalize_diagnosis(source_type)
        previous = diagnoses.get(subject_id)
        if previous is not None and previous[1] != diagnosis:
            raise ValueError(
                f"Conflicting diagnosis labels for {subject_id}: "
                f"{previous[0]!r} and {source_type!r}"
            )
        diagnoses.setdefault(subject_id, (source_type, diagnosis))

    if not diagnoses:
        raise ValueError("No COBRE diagnosis rows were found in the demographics CSV")
    return diagnoses


def inventory_mri_archives(
    archive_paths: Iterable[Path],
) -> dict[str, SubjectInventory]:
    series_by_subject: dict[str, set[tuple[str, str, str]]] = {}
    archives_by_subject: dict[str, set[str]] = {}

    for archive_path in sorted((Path(path) for path in archive_paths), key=lambda p: p.name):
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                match = SUBJECT_PATTERN.search(member.filename.replace("\\", "/"))
                if match is None:
                    continue
                subject_id, session, series = match.groups()
                subject_id = subject_id.upper()
                series_by_subject.setdefault(subject_id, set()).add(
                    (archive_path.name, session, series)
                )
                archives_by_subject.setdefault(subject_id, set()).add(archive_path.name)

    inventory: dict[str, SubjectInventory] = {}
    for subject_id in sorted(series_by_subject):
        subject_series = series_by_subject[subject_id]
        rest = sorted(item for item in subject_series if REST_PATTERN.match(item[2]))
        original_t1 = sorted(
            item for item in subject_series if ORIGINAL_T1_PATTERN.match(item[2])
        )
        rms_t1 = sorted(item for item in subject_series if RMS_T1_PATTERN.match(item[2]))
        selected_t1 = rms_t1 if rms_t1 else original_t1
        inventory[subject_id] = SubjectInventory(
            rest_series=tuple(_format_series(item) for item in rest),
            t1_series=tuple(_format_series(item) for item in selected_t1),
            source_archives=tuple(sorted(archives_by_subject[subject_id])),
        )
    return inventory


def load_target_subject_ids(target_csv: Path) -> set[str]:
    with target_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or "subject_id" not in reader.fieldnames:
            raise ValueError("Target cohort CSV must contain a subject_id column")
        subject_ids = {
            row["subject_id"].strip().upper()
            for row in reader
            if row["subject_id"].strip()
        }
    if not subject_ids:
        raise ValueError("Target cohort CSV contains no subject IDs")
    invalid = sorted(
        subject_id
        for subject_id in subject_ids
        if not re.fullmatch(r"A\d{8}", subject_id)
    )
    if invalid:
        raise ValueError("Invalid target subject IDs: " + ", ".join(invalid))
    return subject_ids


def _format_series(item: tuple[str, str, str]) -> str:
    archive_name, session, series = item
    return f"{archive_name}:{session}:{series}"


def build_manifest(
    diagnoses: Mapping[str, tuple[str, str]],
    inventory: Mapping[str, SubjectInventory],
    target_subject_ids: set[str] | None = None,
) -> list[dict[str, str | int]]:
    manifest_subject_ids = set(diagnoses) | set(inventory)
    if target_subject_ids is not None:
        manifest_subject_ids |= target_subject_ids

    rows: list[dict[str, str | int]] = []
    for subject_id in sorted(manifest_subject_ids):
        diagnosis_record = diagnoses.get(subject_id)
        if diagnosis_record is None:
            source_type, diagnosis = "", "missing"
        else:
            source_type, diagnosis = diagnosis_record
        subject_inventory = inventory.get(subject_id, SubjectInventory())
        downloaded = bool(subject_inventory.source_archives)
        has_rest = bool(subject_inventory.rest_series)
        has_t1 = bool(subject_inventory.t1_series)
        in_target_cohort = (
            target_subject_ids is None or subject_id in target_subject_ids
        )

        reasons: list[str] = []
        if diagnosis_record is None:
            reasons.append("missing_diagnosis")
        elif diagnosis not in SUPPORTED_DIAGNOSES:
            reasons.append("unsupported_diagnosis")
        if not downloaded:
            reasons.append("not_downloaded")
        else:
            if not has_rest:
                reasons.append("missing_resting_state")
            if not has_t1:
                reasons.append("missing_t1")
        if not in_target_cohort:
            reasons.append("outside_target_cohort")

        rows.append(
            {
                "subject_id": subject_id,
                "source_subject_type": source_type,
                "diagnosis": diagnosis,
                "in_target_cohort": "yes" if in_target_cohort else "no",
                "download_status": "downloaded" if downloaded else "not_downloaded",
                "has_resting_state": "yes" if has_rest else "no",
                "has_t1": "yes" if has_t1 else "no",
                "rest_series_count": len(subject_inventory.rest_series),
                "t1_series_count": len(subject_inventory.t1_series),
                "rest_series": ";".join(subject_inventory.rest_series),
                "t1_series": ";".join(subject_inventory.t1_series),
                "source_archives": ";".join(subject_inventory.source_archives),
                "eligibility": "eligible" if not reasons else "exclude",
                "exclusion_reason": ";".join(reasons),
            }
        )
    return rows


def summarise_manifest(rows: list[dict[str, str | int]]) -> dict[str, object]:
    assessment_by_diagnosis: dict[str, int] = {}
    eligible_by_diagnosis: dict[str, int] = {}
    downloaded_by_diagnosis: dict[str, int] = {}
    exclusion_reason_counts: dict[str, int] = {}
    for row in rows:
        diagnosis = str(row["diagnosis"])
        if diagnosis != "missing":
            assessment_by_diagnosis[diagnosis] = assessment_by_diagnosis.get(diagnosis, 0) + 1
        if row["download_status"] == "downloaded":
            downloaded_by_diagnosis[diagnosis] = downloaded_by_diagnosis.get(diagnosis, 0) + 1
        if row["eligibility"] == "eligible":
            eligible_by_diagnosis[diagnosis] = eligible_by_diagnosis.get(diagnosis, 0) + 1
        for reason in str(row["exclusion_reason"]).split(";"):
            if reason:
                exclusion_reason_counts[reason] = exclusion_reason_counts.get(reason, 0) + 1

    return {
        "assessment_subjects": sum(1 for row in rows if row["diagnosis"] != "missing"),
        "assessment_by_diagnosis": dict(sorted(assessment_by_diagnosis.items())),
        "binary_cohort_subjects": sum(
            1 for row in rows if row["diagnosis"] in SUPPORTED_DIAGNOSES
        ),
        "binary_modality_complete_subjects": sum(
            1
            for row in rows
            if row["diagnosis"] in SUPPORTED_DIAGNOSES
            and row["has_resting_state"] == "yes"
            and row["has_t1"] == "yes"
        ),
        "downloaded_subjects": sum(
            1 for row in rows if row["download_status"] == "downloaded"
        ),
        "downloaded_by_diagnosis": dict(sorted(downloaded_by_diagnosis.items())),
        "eligible_subjects": sum(1 for row in rows if row["eligibility"] == "eligible"),
        "eligible_by_diagnosis": dict(sorted(eligible_by_diagnosis.items())),
        "exclusion_reason_counts": dict(sorted(exclusion_reason_counts.items())),
        "manifest_subjects": len(rows),
        "missing_diagnosis_subjects": sum(
            1 for row in rows if row["diagnosis"] == "missing"
        ),
        "subjects_not_downloaded": sum(
            1 for row in rows if row["download_status"] == "not_downloaded"
        ),
        "target_cohort_subjects": sum(
            1 for row in rows if row["in_target_cohort"] == "yes"
        ),
    }


def main(
    assessment_zip: Path,
    mri_dir: Path,
    output_csv: Path,
    summary_json: Path,
    target_subjects_csv: Path | None = None,
) -> None:
    archive_paths = sorted(mri_dir.glob("scan_data*.zip"))
    if not archive_paths:
        raise ValueError(f"No scan_data ZIP files found in {mri_dir}")
    diagnoses = load_cobre_diagnoses(assessment_zip)
    inventory = inventory_mri_archives(archive_paths)
    target_subject_ids = (
        load_target_subject_ids(target_subjects_csv)
        if target_subjects_csv is not None
        else None
    )
    rows = build_manifest(
        diagnoses,
        inventory,
        target_subject_ids=target_subject_ids,
    )
    summary = summarise_manifest(rows)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assessment_zip", type=Path)
    parser.add_argument("mri_dir", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("summary_json", type=Path)
    parser.add_argument("--target-subjects-csv", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(
        arguments.assessment_zip,
        arguments.mri_dir,
        arguments.output_csv,
        arguments.summary_json,
        target_subjects_csv=arguments.target_subjects_csv,
    )
