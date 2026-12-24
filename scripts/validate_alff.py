"""Validate final zALFF files and deterministic MedicalNet tensor preparation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Iterable, Mapping


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.data import load_zalff, prepare_zalff


FIELDNAMES = [
    "subject_id",
    "diagnosis",
    "zalff_path",
    "nifti_shape_xyz",
    "tensor_shape_cdhw",
    "status",
    "reason",
]


def validate_rows(
    rows: Iterable[Mapping[str, str]],
    reference_path: Path,
    reference_subject: str,
) -> list[dict[str, str]]:
    reference = load_zalff(reference_path, reference_subject)
    audit: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in sorted(rows, key=lambda item: item["subject_id"]):
        subject_id = row["subject_id"].strip().upper()
        if subject_id in seen:
            raise ValueError(f"Duplicate subject ID {subject_id}")
        seen.add(subject_id)
        path = Path(row["zalff_path"].strip())
        result = {
            "subject_id": subject_id,
            "diagnosis": row["diagnosis"].strip(),
            "zalff_path": str(path),
            "nifti_shape_xyz": "",
            "tensor_shape_cdhw": "",
            "status": "fail",
            "reason": "",
        }
        try:
            loaded = load_zalff(path, subject_id, expected_affine=reference.affine)
            tensor = prepare_zalff(loaded.volume)
            result["nifti_shape_xyz"] = "x".join(map(str, loaded.volume.shape))
            result["tensor_shape_cdhw"] = "x".join(map(str, tensor.shape))
            result["status"] = "pass"
        except (FileNotFoundError, ValueError) as error:
            result["reason"] = str(error)
        audit.append(result)
    if not audit:
        raise ValueError("zALFF manifest contains no subjects")
    return audit


def main(
    manifest_csv: Path,
    reference_path: Path,
    reference_subject: str,
    output_csv: Path,
    summary_json: Path,
) -> None:
    with manifest_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject_id", "diagnosis", "zalff_path"}
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("zALFF manifest is missing columns: " + ", ".join(missing))
        audit = validate_rows(reader, reference_path, reference_subject)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit)
    summary = {
        "subjects": len(audit),
        "pass": sum(row["status"] == "pass" for row in audit),
        "fail": sum(row["status"] == "fail" for row in audit),
        "reference_subject": reference_subject,
        "reference_path": str(reference_path),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_csv", type=Path)
    parser.add_argument("reference_path", type=Path)
    parser.add_argument("reference_subject")
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("summary_json", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(
        arguments.manifest_csv,
        arguments.reference_path,
        arguments.reference_subject,
        arguments.output_csv,
        arguments.summary_json,
    )
