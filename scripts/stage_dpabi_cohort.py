"""Stage canonical, conversion-clean COBRE NIfTI pairs for DPABI motion QC."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
from typing import Iterable, Mapping


MANIFEST_FIELDNAMES = [
    "subject_id",
    "diagnosis",
    "staging_status",
    "hold_reason",
    "rest_input",
    "t1_input",
    "rest_output",
    "t1_output",
]


def build_staging_records(
    audit_rows: Iterable[Mapping[str, str]],
) -> list[dict[str, str]]:
    by_subject: dict[str, dict[str, Mapping[str, str]]] = {}
    diagnoses: dict[str, str] = {}
    for row in audit_rows:
        subject_id = row["subject_id"].strip().upper()
        modality = row["modality"].strip().casefold()
        if modality not in {"rest", "t1"}:
            raise ValueError(f"Unsupported modality {modality!r} for {subject_id}")
        if modality in by_subject.setdefault(subject_id, {}):
            raise ValueError(f"Duplicate {modality} audit row for {subject_id}")
        by_subject[subject_id][modality] = row
        diagnosis = row["diagnosis"].strip()
        if subject_id in diagnoses and diagnoses[subject_id] != diagnosis:
            raise ValueError(f"Conflicting diagnoses for {subject_id}")
        diagnoses[subject_id] = diagnosis

    records: list[dict[str, str]] = []
    for subject_id in sorted(by_subject):
        modalities = by_subject[subject_id]
        missing = sorted({"rest", "t1"} - set(modalities))
        if missing:
            raise ValueError(
                f"Missing conversion audit row for {subject_id}: {', '.join(missing)}"
            )
        hold_reasons: list[str] = []
        for modality in ("rest", "t1"):
            row = modalities[modality]
            if row["status"].strip().casefold() != "pass":
                detail = row.get("protocol_flag", "").strip() or row["status"].strip()
                hold_reasons.append(f"{modality}:{detail}")
        records.append(
            {
                "subject_id": subject_id,
                "diagnosis": diagnoses[subject_id],
                "staging_status": "hold" if hold_reasons else "ready",
                "hold_reason": ";".join(hold_reasons),
                "rest_input": modalities["rest"]["output_nii"].strip(),
                "t1_input": modalities["t1"]["output_nii"].strip(),
                "rest_output": "",
                "t1_output": "",
            }
        )
    if not records:
        raise ValueError("Conversion audit contains no subjects")
    return records


def _gzip_uncompressed_size(path: Path) -> int:
    with path.open("rb") as stream:
        stream.seek(-4, 2)
        return int.from_bytes(stream.read(4), "little")


def _stage_nifti(source: Path, destination: Path) -> str:
    if not source.is_file():
        raise ValueError(f"Canonical NIfTI input does not exist: {source}")
    if not source.name.casefold().endswith(".nii.gz"):
        raise ValueError(f"Expected a gzipped NIfTI input: {source}")
    expected_size = _gzip_uncompressed_size(source)
    if destination.is_file():
        if destination.stat().st_size != expected_size:
            raise ValueError(f"Existing staged NIfTI has the wrong size: {destination}")
        return "existing"

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        partial.unlink()
    with gzip.open(source, "rb") as input_stream, partial.open("xb") as output_stream:
        shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
    if partial.stat().st_size != expected_size:
        raise ValueError(f"Staged NIfTI has the wrong size: {partial}")
    partial.replace(destination)
    return "staged"


def _write_dpabi_metadata(records: list[Mapping[str, str]], dpabi_root: Path) -> None:
    subject_ids = [row["subject_id"] for row in records]
    (dpabi_root / "subjects_motion_qc.txt").write_text(
        "".join(f"{subject_id}\n" for subject_id in subject_ids),
        encoding="ascii",
        newline="\n",
    )
    (dpabi_root / "TRInfo.tsv").write_text(
        "Subject ID\tTR\tSlice Number\tTime Points\tVoxel Size\n"
        + "".join(
            f"{subject_id}\t2\t33\t150\t3.75 3.75 4.55\n"
            for subject_id in subject_ids
        ),
        encoding="ascii",
        newline="\n",
    )
    (dpabi_root / "SliceOrderInfo.tsv").write_text(
        "Subject ID\tSlice Order\n"
        + "".join(f"{subject_id}\tIA\n" for subject_id in subject_ids),
        encoding="ascii",
        newline="\n",
    )


def stage_records(
    records: Iterable[dict[str, str]],
    dpabi_root: Path,
) -> list[dict[str, str]]:
    record_list = list(records)
    ready = [row for row in record_list if row["staging_status"] == "ready"]
    if not ready:
        raise ValueError("No conversion-clean subject pairs are ready for staging")
    dpabi_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, str]] = []
    for row in ready:
        subject_id = row["subject_id"]
        rest_output = dpabi_root / "FunImg" / subject_id / f"{subject_id}_rest.nii"
        t1_output = dpabi_root / "T1Img" / subject_id / f"{subject_id}_T1w.nii"
        rest_state = _stage_nifti(Path(row["rest_input"]), rest_output)
        t1_state = _stage_nifti(Path(row["t1_input"]), t1_output)
        row["rest_output"] = str(rest_output)
        row["t1_output"] = str(t1_output)
        results.append(
            {
                "subject_id": subject_id,
                "rest_state": rest_state,
                "t1_state": t1_state,
            }
        )
    _write_dpabi_metadata(ready, dpabi_root)
    return results


def summarise(
    records: Iterable[Mapping[str, str]],
    results: Iterable[Mapping[str, str]],
) -> dict[str, object]:
    record_list = list(records)
    result_list = list(results)
    ready = [row for row in record_list if row["staging_status"] == "ready"]
    held = [row for row in record_list if row["staging_status"] == "hold"]
    return {
        "ready_subjects": len(ready),
        "held_subjects": len(held),
        "ready_by_diagnosis": {
            diagnosis: sum(row["diagnosis"] == diagnosis for row in ready)
            for diagnosis in sorted({row["diagnosis"] for row in ready})
        },
        "held_by_diagnosis": {
            diagnosis: sum(row["diagnosis"] == diagnosis for row in held)
            for diagnosis in sorted({row["diagnosis"] for row in held})
        },
        "newly_staged_files": sum(
            result[key] == "staged"
            for result in result_list
            for key in ("rest_state", "t1_state")
        ),
        "existing_staged_files": sum(
            result[key] == "existing"
            for result in result_list
            for key in ("rest_state", "t1_state")
        ),
    }


def main(
    audit_csv: Path,
    dpabi_root: Path,
    manifest_csv: Path,
    summary_json: Path,
) -> None:
    with audit_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {
            "subject_id",
            "diagnosis",
            "modality",
            "output_nii",
            "protocol_flag",
            "status",
        }
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Conversion audit is missing columns: " + ", ".join(missing))
        records = build_staging_records(reader)
    results = stage_records(records, dpabi_root)

    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    with manifest_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=MANIFEST_FIELDNAMES,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summarise(records, results), indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_csv", type=Path)
    parser.add_argument("dpabi_root", type=Path)
    parser.add_argument("manifest_csv", type=Path)
    parser.add_argument("summary_json", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(
        arguments.audit_csv,
        arguments.dpabi_root,
        arguments.manifest_csv,
        arguments.summary_json,
    )
