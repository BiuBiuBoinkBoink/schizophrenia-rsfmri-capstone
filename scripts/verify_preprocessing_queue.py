"""Verify selected preprocessing series against the downloaded MRI archives."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Iterable, Mapping
import zipfile


DICOM_MEMBER_PATTERN = re.compile(
    r"(?:^|/)(A\d{8})/(Session_\d+)/([^/]+)/[^/]+\.dcm$",
    re.IGNORECASE,
)

AUDIT_FIELDNAMES = [
    "subject_id",
    "rest_dicom_files",
    "rest_uncompressed_bytes",
    "t1_dicom_files",
    "t1_uncompressed_bytes",
    "verification",
]

REQUIRED_QUEUE_FIELDS = {
    "subject_id",
    "diagnosis",
    "rest_archive",
    "rest_session",
    "rest_series",
    "t1_archive",
    "t1_session",
    "t1_series",
}


def verify_queue(
    queue_rows: Iterable[Mapping[str, str]],
    archive_dir: Path,
) -> tuple[list[dict[str, str | int]], dict[str, int]]:
    rows = list(queue_rows)
    if not rows:
        raise ValueError("Preprocessing queue contains no subjects")

    seen_subjects: set[str] = set()
    targets_by_archive: dict[str, dict[tuple[str, str, str], tuple[int, str]]] = {}
    counts: list[dict[str, int]] = []
    for row_index, row in enumerate(rows):
        subject_id = row["subject_id"].strip().upper()
        if subject_id in seen_subjects:
            raise ValueError(f"Duplicate queued subject ID {subject_id}")
        seen_subjects.add(subject_id)
        counts.append(
            {
                "rest_dicom_files": 0,
                "rest_uncompressed_bytes": 0,
                "t1_dicom_files": 0,
                "t1_uncompressed_bytes": 0,
            }
        )
        for modality in ("rest", "t1"):
            archive_name = row[f"{modality}_archive"].strip()
            key = (
                subject_id.casefold(),
                row[f"{modality}_session"].strip().casefold(),
                row[f"{modality}_series"].strip().casefold(),
            )
            archive_targets = targets_by_archive.setdefault(archive_name, {})
            if key in archive_targets:
                raise ValueError(
                    f"Duplicate selected series in {archive_name}: "
                    f"{subject_id}:{row[f'{modality}_session']}:"
                    f"{row[f'{modality}_series']}"
                )
            archive_targets[key] = (row_index, modality)

    for archive_name, targets in sorted(targets_by_archive.items()):
        archive_path = archive_dir / archive_name
        if not archive_path.is_file():
            raise ValueError(f"Queued archive does not exist: {archive_path}")
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                match = DICOM_MEMBER_PATTERN.search(
                    member.filename.replace("\\", "/")
                )
                if match is None:
                    continue
                key = tuple(value.casefold() for value in match.groups())
                target = targets.get(key)
                if target is None:
                    continue
                row_index, modality = target
                counts[row_index][f"{modality}_dicom_files"] += 1
                counts[row_index][f"{modality}_uncompressed_bytes"] += member.file_size

    audit: list[dict[str, str | int]] = []
    for row, subject_counts in zip(rows, counts, strict=True):
        subject_id = row["subject_id"].strip().upper()
        for modality in ("rest", "t1"):
            if subject_counts[f"{modality}_dicom_files"] == 0:
                raise ValueError(
                    f"{subject_id} {modality} series has no DICOM files in "
                    f"{row[f'{modality}_archive']}"
                )
        audit.append(
            {
                "subject_id": subject_id,
                **subject_counts,
                "verification": "pass",
            }
        )

    summary = {
        "archive_count": len(targets_by_archive),
        "rest_dicom_files": sum(row["rest_dicom_files"] for row in counts),
        "selected_subjects": len(rows),
        "t1_dicom_files": sum(row["t1_dicom_files"] for row in counts),
        "total_uncompressed_bytes": sum(
            row["rest_uncompressed_bytes"] + row["t1_uncompressed_bytes"]
            for row in counts
        ),
        "verified_subjects": len(audit),
    }
    return audit, summary


def main(
    queue_csv: Path,
    archive_dir: Path,
    audit_csv: Path,
    summary_json: Path,
) -> None:
    with queue_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = sorted(REQUIRED_QUEUE_FIELDS - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Queue is missing columns: " + ", ".join(missing))
        audit, summary = verify_queue(reader, archive_dir)

    audit_csv.parent.mkdir(parents=True, exist_ok=True)
    with audit_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=AUDIT_FIELDNAMES,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(audit)

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue_csv", type=Path)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("audit_csv", type=Path)
    parser.add_argument("summary_json", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(
        arguments.queue_csv,
        arguments.archive_dir,
        arguments.audit_csv,
        arguments.summary_json,
    )
