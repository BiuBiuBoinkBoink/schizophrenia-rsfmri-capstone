"""Summarise DPABI realignment metrics under both candidate motion policies."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


AUDIT_FIELDNAMES = [
    "subject_id",
    "diagnosis",
    "processing_status",
    "volumes_after_discard",
    "max_translation_mm",
    "max_rotation_deg",
    "mean_fd_power_mm",
    "median_fd_power_mm",
    "max_fd_power_mm",
    "fd_threshold_mm",
    "high_motion_volumes",
    "high_motion_percent",
    "pilot_3mm_status",
    "pilot_3mm_exclusion_reasons",
    "chapter3_status",
    "chapter3_exclusion_reasons",
]


def compute_motion_metrics(
    subject_id: str,
    motion: np.ndarray,
    fd_power: np.ndarray,
) -> dict[str, object]:
    motion_array = np.asarray(motion, dtype=float)
    fd_array = np.asarray(fd_power, dtype=float).reshape(-1)
    if motion_array.ndim != 2 or motion_array.shape[1] != 6:
        raise ValueError(
            f"{subject_id} motion parameters must have six columns, got "
            f"{motion_array.shape}"
        )
    if motion_array.shape[0] != fd_array.size:
        raise ValueError(
            f"{subject_id} motion rows ({motion_array.shape[0]}) do not match "
            f"FD rows ({fd_array.size})"
        )
    if not np.isfinite(motion_array).all() or not np.isfinite(fd_array).all():
        raise ValueError(f"{subject_id} motion inputs must contain only finite values")

    translations = motion_array[:, :3]
    rotations_deg = np.rad2deg(motion_array[:, 3:])
    max_translation = float(np.max(np.abs(translations)))
    max_rotation = float(np.max(np.abs(rotations_deg)))
    mean_fd = float(np.mean(fd_array))
    high_motion = fd_array > 0.5
    high_motion_volumes = int(np.sum(high_motion))
    high_motion_percent = float(100.0 * np.mean(high_motion))

    pilot_reasons: list[str] = []
    if max_translation > 3.0:
        pilot_reasons.append("max_translation_above_3_mm")
    if max_rotation > 3.0:
        pilot_reasons.append("max_rotation_above_3_deg")

    chapter3_reasons: list[str] = []
    if max_translation > 2.0:
        chapter3_reasons.append("max_translation_above_2_mm")
    if max_rotation > 2.0:
        chapter3_reasons.append("max_rotation_above_2_deg")
    if mean_fd > 0.20:
        chapter3_reasons.append("mean_fd_above_0.20_mm")
    if high_motion_percent > 20.0:
        chapter3_reasons.append("high_motion_percent_above_20")

    return {
        "subject_id": subject_id,
        "processing_status": "complete",
        "volumes_after_discard": int(fd_array.size),
        "max_translation_mm": max_translation,
        "max_rotation_deg": max_rotation,
        "mean_fd_power_mm": mean_fd,
        "median_fd_power_mm": float(np.median(fd_array)),
        "max_fd_power_mm": float(np.max(fd_array)),
        "fd_threshold_mm": 0.5,
        "high_motion_volumes": high_motion_volumes,
        "high_motion_percent": high_motion_percent,
        "pilot_3mm_status": "FAIL" if pilot_reasons else "PASS",
        "pilot_3mm_exclusion_reasons": ";".join(pilot_reasons),
        "chapter3_status": "FAIL" if chapter3_reasons else "PASS",
        "chapter3_exclusion_reasons": ";".join(chapter3_reasons),
    }


def build_motion_audit(
    manifest_rows: Iterable[Mapping[str, str]],
    dpabi_root: Path,
) -> list[dict[str, object]]:
    audit: list[dict[str, object]] = []
    for row in sorted(manifest_rows, key=lambda item: item["subject_id"]):
        if row["staging_status"].strip().casefold() != "ready":
            continue
        subject_id = row["subject_id"].strip().upper()
        motion_dir = dpabi_root / "RealignParameter" / subject_id
        rp_path = motion_dir / f"rp_a{subject_id}_rest.txt"
        fd_path = motion_dir / f"FD_Power_{subject_id}.txt"
        if not rp_path.is_file() or not fd_path.is_file():
            audit.append(
                {
                    "subject_id": subject_id,
                    "diagnosis": row["diagnosis"].strip(),
                    "processing_status": "incomplete",
                    **{field: "" for field in AUDIT_FIELDNAMES[3:]},
                }
            )
            continue
        metrics = compute_motion_metrics(
            subject_id,
            np.loadtxt(rp_path),
            np.loadtxt(fd_path),
        )
        audit.append({"diagnosis": row["diagnosis"].strip(), **metrics})
    if not audit:
        raise ValueError("Staging manifest contains no ready subjects")
    return audit


def summarise(audit: Iterable[Mapping[str, object]]) -> dict[str, object]:
    rows = list(audit)
    complete = [row for row in rows if row["processing_status"] == "complete"]
    diagnoses = sorted({str(row["diagnosis"]) for row in complete})

    def policy_by_diagnosis(field: str) -> dict[str, dict[str, int]]:
        return {
            diagnosis: {
                "pass": sum(
                    row["diagnosis"] == diagnosis and row[field] == "PASS"
                    for row in complete
                ),
                "fail": sum(
                    row["diagnosis"] == diagnosis and row[field] == "FAIL"
                    for row in complete
                ),
            }
            for diagnosis in diagnoses
        }

    return {
        "expected_subjects": len(rows),
        "complete_subjects": len(complete),
        "incomplete_subjects": len(rows) - len(complete),
        "pilot_3mm_pass_subjects": sum(
            row["pilot_3mm_status"] == "PASS" for row in complete
        ),
        "pilot_3mm_fail_subjects": sum(
            row["pilot_3mm_status"] == "FAIL" for row in complete
        ),
        "chapter3_pass_subjects": sum(
            row["chapter3_status"] == "PASS" for row in complete
        ),
        "chapter3_fail_subjects": sum(
            row["chapter3_status"] == "FAIL" for row in complete
        ),
        "pilot_3mm_by_diagnosis": policy_by_diagnosis("pilot_3mm_status"),
        "chapter3_by_diagnosis": policy_by_diagnosis("chapter3_status"),
    }


def main(
    manifest_csv: Path,
    dpabi_root: Path,
    output_csv: Path,
    summary_json: Path,
) -> None:
    with manifest_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject_id", "diagnosis", "staging_status"}
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Staging manifest is missing columns: " + ", ".join(missing))
        audit = build_motion_audit(reader, dpabi_root)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summarise(audit), indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_csv", type=Path)
    parser.add_argument("dpabi_root", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("summary_json", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(
        arguments.manifest_csv,
        arguments.dpabi_root,
        arguments.output_csv,
        arguments.summary_json,
    )
