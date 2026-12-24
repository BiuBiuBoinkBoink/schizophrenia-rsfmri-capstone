"""Convert the selected cohort DICOM series to NIfTI with dcm2niix."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
import struct
import subprocess
from typing import Iterable, Mapping


AUDIT_FIELDNAMES = [
    "subject_id",
    "diagnosis",
    "modality",
    "session",
    "conversion_state",
    "output_nii",
    "secondary_outputs",
    "shape",
    "voxel_sizes",
    "volumes",
    "tr_seconds",
    "protocol_flag",
    "status",
]


@dataclass(frozen=True)
class ConversionJob:
    subject_id: str
    diagnosis: str
    modality: str
    session: str
    input_dir: Path
    output_dir: Path
    output_stem: str
    output_nii: Path
    output_json: Path


def _session_number(session: str) -> int:
    match = re.fullmatch(r"Session_(\d+)", session, re.IGNORECASE)
    if match is None:
        raise ValueError(f"Invalid queued session {session!r}")
    return int(match.group(1))


def build_conversion_jobs(
    queue_rows: Iterable[Mapping[str, str]],
    dicom_root: Path,
    nifti_root: Path,
) -> list[ConversionJob]:
    jobs: list[ConversionJob] = []
    output_paths: set[Path] = set()
    seen_subjects: set[str] = set()
    for row in sorted(queue_rows, key=lambda item: item["subject_id"]):
        subject_id = row["subject_id"].strip().upper()
        if subject_id in seen_subjects:
            raise ValueError(f"Duplicate queued subject ID {subject_id}")
        seen_subjects.add(subject_id)
        diagnosis = row["diagnosis"].strip()
        for modality in ("rest", "t1"):
            session = row[f"{modality}_session"].strip()
            session_number = _session_number(session)
            session_label = f"ses-{session_number:02d}"
            if modality == "rest":
                input_modality = "rest"
                output_modality = "func"
                suffix = "task-rest_bold"
            else:
                input_modality = (
                    "t1-rms"
                    if "_rms_" in row["t1_series"].strip().casefold()
                    else "t1"
                )
                output_modality = "anat"
                suffix = "T1w"
            input_dir = (
                dicom_root / f"sub-{subject_id}" / session_label / input_modality
            )
            if not input_dir.is_dir():
                raise ValueError(f"DICOM input directory does not exist: {input_dir}")
            output_dir = (
                nifti_root / f"sub-{subject_id}" / session_label / output_modality
            )
            output_stem = f"sub-{subject_id}_{session_label}_{suffix}"
            output_nii = output_dir / f"{output_stem}.nii.gz"
            output_json = output_dir / f"{output_stem}.json"
            if output_nii in output_paths:
                raise ValueError(f"Duplicate conversion output: {output_nii}")
            output_paths.add(output_nii)
            jobs.append(
                ConversionJob(
                    subject_id=subject_id,
                    diagnosis=diagnosis,
                    modality=modality,
                    session=session_label,
                    input_dir=input_dir,
                    output_dir=output_dir,
                    output_stem=output_stem,
                    output_nii=output_nii,
                    output_json=output_json,
                )
            )
    if not jobs:
        raise ValueError("Preprocessing queue contains no subjects")
    return jobs


def _read_nifti_header(path: Path) -> tuple[tuple[int, ...], tuple[float, ...]]:
    opener = gzip.open if path.name.casefold().endswith(".nii.gz") else Path.open
    if opener is gzip.open:
        with gzip.open(path, "rb") as stream:
            header = stream.read(348)
    else:
        with path.open("rb") as stream:
            header = stream.read(348)
    if len(header) != 348:
        raise ValueError(f"NIfTI header is incomplete: {path}")
    if struct.unpack("<i", header[:4])[0] == 348:
        endian = "<"
    elif struct.unpack(">i", header[:4])[0] == 348:
        endian = ">"
    else:
        raise ValueError(f"NIfTI header size is invalid: {path}")
    dimensions = struct.unpack(endian + "8h", header[40:56])
    rank = int(dimensions[0])
    if rank < 1 or rank > 7:
        raise ValueError(f"NIfTI dimension rank is invalid: {path}")
    shape = tuple(int(value) for value in dimensions[1 : rank + 1])
    if any(value <= 0 for value in shape):
        raise ValueError(f"NIfTI dimensions must be positive: {path}")
    pixel_dimensions = struct.unpack(endian + "8f", header[76:108])
    zooms = tuple(abs(float(value)) for value in pixel_dimensions[1 : rank + 1])
    return shape, zooms


def validate_conversion_output(job: ConversionJob) -> dict[str, object]:
    if not job.output_nii.is_file():
        raise ValueError(f"Missing NIfTI output: {job.output_nii}")
    if not job.output_json.is_file():
        raise ValueError(f"Missing JSON sidecar: {job.output_json}")
    metadata = json.loads(job.output_json.read_text(encoding="utf-8-sig"))
    if metadata.get("ConversionSoftware") != "dcm2niix":
        raise ValueError(f"Unexpected conversion software in {job.output_json}")

    shape, zooms = _read_nifti_header(job.output_nii)
    flags: list[str] = []
    secondary_outputs = sorted(
        path.name
        for path in job.output_dir.glob(f"{job.output_stem}_*.nii.gz")
        if path != job.output_nii
    )
    volumes: int | str = ""
    tr_seconds: float | str = ""
    if job.modality == "rest":
        if len(shape) != 4:
            raise ValueError(f"{job.subject_id} rest output must be 4D")
        volumes = shape[3]
        tr_seconds = zooms[3]
        if sorted(shape[:3]) != [33, 64, 64]:
            flags.append("unexpected_rest_shape")
        if volumes != 150:
            flags.append("unexpected_rest_volume_count")
        if abs(float(tr_seconds) - 2.0) > 1e-4:
            flags.append("unexpected_rest_tr")
    elif job.modality == "t1":
        if len(shape) != 3:
            raise ValueError(f"{job.subject_id} T1 output must be 3D")
        if sorted(shape) != [192, 256, 256]:
            flags.append("unexpected_t1_shape")
        if any(abs(value - 1.0) > 1e-4 for value in zooms[:3]):
            flags.append("unexpected_t1_voxel_size")
    else:
        raise ValueError(f"Unsupported conversion modality {job.modality!r}")
    if secondary_outputs:
        flags.append("secondary_conversion_output")

    return {
        "subject_id": job.subject_id,
        "diagnosis": job.diagnosis,
        "modality": job.modality,
        "session": job.session,
        "conversion_state": "",
        "output_nii": str(job.output_nii),
        "secondary_outputs": ";".join(secondary_outputs),
        "shape": "x".join(str(value) for value in shape),
        "voxel_sizes": "x".join(f"{value:.6g}" for value in zooms),
        "volumes": volumes,
        "tr_seconds": tr_seconds,
        "protocol_flag": ";".join(flags),
        "status": "review" if flags else "pass",
    }


def convert_jobs(jobs: Iterable[ConversionJob], dcm2niix: Path) -> list[dict[str, object]]:
    if not dcm2niix.is_file():
        raise ValueError(f"dcm2niix executable does not exist: {dcm2niix}")
    job_list = list(jobs)
    audit: list[dict[str, object]] = []
    for index, job in enumerate(job_list, start=1):
        nii_exists = job.output_nii.is_file()
        json_exists = job.output_json.is_file()
        if nii_exists != json_exists:
            raise ValueError(
                f"Partial conversion output exists for {job.subject_id} {job.modality}"
            )
        if nii_exists:
            conversion_state = "existing"
        else:
            job.output_dir.mkdir(parents=True, exist_ok=True)
            command = [
                str(dcm2niix),
                "-b",
                "y",
                "-ba",
                "y",
                "-z",
                "y",
                "-w",
                "0",
                "-f",
                job.output_stem,
                "-o",
                str(job.output_dir),
                str(job.input_dir),
            ]
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"dcm2niix failed for {job.subject_id} {job.modality}: "
                    f"{result.stdout}\n{result.stderr}"
                )
            conversion_state = "converted"
        row = validate_conversion_output(job)
        row["conversion_state"] = conversion_state
        audit.append(row)
        print(
            f"[{index}/{len(job_list)}] {job.subject_id} {job.modality} "
            f"{row['status']}",
            flush=True,
        )
    return audit


def summarise_audit(audit: Iterable[Mapping[str, object]]) -> dict[str, object]:
    rows = list(audit)
    return {
        "converted_jobs": sum(row["conversion_state"] == "converted" for row in rows),
        "existing_jobs": sum(row["conversion_state"] == "existing" for row in rows),
        "pass_jobs": sum(row["status"] == "pass" for row in rows),
        "review_jobs": sum(row["status"] == "review" for row in rows),
        "secondary_output_jobs": sum(bool(row["secondary_outputs"]) for row in rows),
        "secondary_nifti_files": sum(
            len(str(row["secondary_outputs"]).split(";"))
            for row in rows
            if row["secondary_outputs"]
        ),
        "selected_subjects": len({str(row["subject_id"]) for row in rows}),
        "total_jobs": len(rows),
    }


def main(
    queue_csv: Path,
    dicom_root: Path,
    nifti_root: Path,
    dcm2niix: Path,
    audit_csv: Path,
    summary_json: Path,
) -> None:
    with queue_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {
            "subject_id",
            "diagnosis",
            "rest_session",
            "rest_series",
            "t1_session",
            "t1_series",
        }
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Queue is missing columns: " + ", ".join(missing))
        jobs = build_conversion_jobs(reader, dicom_root, nifti_root)
    audit = convert_jobs(jobs, dcm2niix)

    audit_csv.parent.mkdir(parents=True, exist_ok=True)
    with audit_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summarise_audit(audit), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue_csv", type=Path)
    parser.add_argument("dicom_root", type=Path)
    parser.add_argument("nifti_root", type=Path)
    parser.add_argument("dcm2niix", type=Path)
    parser.add_argument("audit_csv", type=Path)
    parser.add_argument("summary_json", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(
        arguments.queue_csv,
        arguments.dicom_root,
        arguments.nifti_root,
        arguments.dcm2niix,
        arguments.audit_csv,
        arguments.summary_json,
    )
