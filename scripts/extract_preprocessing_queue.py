"""Extract selected DICOM series into an interruption-safe cohort folder."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from typing import Iterable, Mapping
import zipfile
import zlib


DICOM_MEMBER_PATTERN = re.compile(
    r"(?:^|/)(A\d{8})/(Session_(\d+))/([^/]+)/([^/]+\.dcm)$",
    re.IGNORECASE,
)

REQUIRED_QUEUE_FIELDS = {
    "subject_id",
    "rest_archive",
    "rest_session",
    "rest_series",
    "t1_archive",
    "t1_session",
    "t1_series",
}


def _file_crc32(path: Path) -> int:
    checksum = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF


def extract_queue(
    queue_rows: Iterable[Mapping[str, str]],
    archive_dir: Path,
    output_root: Path,
) -> dict[str, int]:
    rows = list(queue_rows)
    if not rows:
        raise ValueError("Preprocessing queue contains no subjects")

    targets_by_archive: dict[
        str,
        dict[tuple[str, str, str], tuple[str, str, int]],
    ] = {}
    seen_subjects: set[str] = set()
    for row in rows:
        subject_id = row["subject_id"].strip().upper()
        if subject_id in seen_subjects:
            raise ValueError(f"Duplicate queued subject ID {subject_id}")
        seen_subjects.add(subject_id)
        for modality in ("rest", "t1"):
            archive_name = row[f"{modality}_archive"].strip()
            session = row[f"{modality}_session"].strip()
            series = row[f"{modality}_series"].strip()
            session_match = re.fullmatch(r"Session_(\d+)", session, re.IGNORECASE)
            if session_match is None:
                raise ValueError(f"Invalid queued session {session!r}")
            key = (
                subject_id.casefold(),
                session.casefold(),
                series.casefold(),
            )
            targets = targets_by_archive.setdefault(archive_name, {})
            if key in targets:
                raise ValueError(
                    f"Duplicate selected series in {archive_name}: "
                    f"{subject_id}:{session}:{row[f'{modality}_series']}"
                )
            output_modality = (
                "t1-rms"
                if modality == "t1" and "_rms_" in series.casefold()
                else modality
            )
            targets[key] = (
                subject_id,
                output_modality,
                int(session_match.group(1)),
            )

    extracted_files = 0
    skipped_files = 0
    extracted_bytes = 0
    matched_targets: set[tuple[str, tuple[str, str, str]]] = set()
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
                subject_id, session, session_number, series, filename = match.groups()
                key = (
                    subject_id.casefold(),
                    session.casefold(),
                    series.casefold(),
                )
                target = targets.get(key)
                if target is None:
                    continue
                selected_subject, modality, selected_session_number = target
                if int(session_number) != selected_session_number:
                    raise ValueError(
                        f"Session parsing mismatch for {member.filename}"
                    )
                matched_targets.add((archive_name, key))
                safe_filename = PurePosixPath(filename).name
                destination = (
                    output_root
                    / f"sub-{selected_subject}"
                    / f"ses-{selected_session_number:02d}"
                    / modality
                    / safe_filename
                )
                if destination.exists():
                    if destination.stat().st_size != member.file_size:
                        raise ValueError(
                            f"Existing file has wrong size: {destination}"
                        )
                    if _file_crc32(destination) != member.CRC:
                        raise ValueError(
                            f"Existing file failed CRC check: {destination}"
                        )
                    skipped_files += 1
                    continue

                destination.parent.mkdir(parents=True, exist_ok=True)
                partial_path = destination.with_name(destination.name + ".part")
                try:
                    with archive.open(member) as source, partial_path.open("wb") as target_stream:
                        shutil.copyfileobj(source, target_stream, length=1024 * 1024)
                    if partial_path.stat().st_size != member.file_size:
                        raise ValueError(
                            f"Extracted file has wrong size: {partial_path}"
                        )
                    partial_path.replace(destination)
                except Exception:
                    if partial_path.exists():
                        partial_path.unlink()
                    raise
                extracted_files += 1
                extracted_bytes += member.file_size

    expected_targets = {
        (archive_name, key)
        for archive_name, targets in targets_by_archive.items()
        for key in targets
    }
    missing_targets = sorted(expected_targets - matched_targets)
    if missing_targets:
        archive_name, key = missing_targets[0]
        subject_id, session, series = key
        raise ValueError(
            "Selected series has no DICOM files: "
            f"{archive_name}:{subject_id}:{session}:{series}"
        )

    return {
        "archive_count": len(targets_by_archive),
        "extracted_bytes": extracted_bytes,
        "extracted_files": extracted_files,
        "selected_subjects": len(rows),
        "skipped_existing_files": skipped_files,
        "verified_dicom_files": extracted_files + skipped_files,
    }


def main(
    queue_csv: Path,
    archive_dir: Path,
    output_root: Path,
    summary_json: Path,
) -> None:
    with queue_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = sorted(REQUIRED_QUEUE_FIELDS - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Queue is missing columns: " + ", ".join(missing))
        summary = extract_queue(reader, archive_dir, output_root)

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue_csv", type=Path)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("summary_json", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(
        arguments.queue_csv,
        arguments.archive_dir,
        arguments.output_root,
        arguments.summary_json,
    )
