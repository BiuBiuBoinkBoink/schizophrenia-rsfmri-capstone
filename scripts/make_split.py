"""Create and checksum-lock one deterministic stratified subject split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

from sklearn.model_selection import train_test_split


SPLIT_FIELDNAMES = ["subject_id", "diagnosis", "split", "zalff_path"]
BLINDED_FIELDNAMES = ["subject_id", "split", "zalff_path"]
VALID_DIAGNOSES = {"healthy_control", "schizophrenia"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalise_rows(rows: Iterable[Mapping[str, str]]) -> list[dict[str, str]]:
    normalised = []
    seen: set[str] = set()
    for row in rows:
        subject_id = row["subject_id"].strip().upper()
        diagnosis = row["diagnosis"].strip()
        zalff_path = row["zalff_path"].strip()
        if subject_id in seen:
            raise ValueError(f"Duplicate subject ID {subject_id}")
        if diagnosis not in VALID_DIAGNOSES:
            raise ValueError(f"Unsupported diagnosis for {subject_id}: {diagnosis}")
        if not zalff_path:
            raise ValueError(f"Missing zALFF path for {subject_id}")
        seen.add(subject_id)
        normalised.append(
            {
                "subject_id": subject_id,
                "diagnosis": diagnosis,
                "zalff_path": zalff_path,
            }
        )
    if not normalised:
        raise ValueError("Subject manifest contains no rows")
    present = {row["diagnosis"] for row in normalised}
    if present != VALID_DIAGNOSES:
        raise ValueError("Subject manifest must contain both supported diagnoses")
    return sorted(normalised, key=lambda row: row["subject_id"])


def make_split(
    rows: Iterable[Mapping[str, str]],
    seed: int = 42,
) -> list[dict[str, str]]:
    normalised = _normalise_rows(rows)
    labels = [row["diagnosis"] for row in normalised]
    train, holdout = train_test_split(
        normalised,
        test_size=0.30,
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )
    holdout_labels = [row["diagnosis"] for row in holdout]
    validation, test = train_test_split(
        holdout,
        test_size=0.50,
        random_state=seed,
        shuffle=True,
        stratify=holdout_labels,
    )

    assignment = {
        row["subject_id"]: split
        for split, selected in (
            ("train", train),
            ("validation", validation),
            ("test", test),
        )
        for row in selected
    }
    return [
        {**row, "split": assignment[row["subject_id"]]}
        for row in normalised
    ]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {field: row[field] for field in fieldnames}
            for row in rows
        )


def write_split_outputs(
    rows: list[dict[str, str]],
    source_manifest: Path,
    split_csv: Path,
    lock_json: Path,
    tuning_csv: Path,
    blinded_test_csv: Path,
    seed: int = 42,
) -> None:
    ordered = sorted(rows, key=lambda row: row["subject_id"])
    _write_csv(split_csv, SPLIT_FIELDNAMES, ordered)
    _write_csv(
        tuning_csv,
        SPLIT_FIELDNAMES,
        [row for row in ordered if row["split"] in {"train", "validation"}],
    )
    _write_csv(
        blinded_test_csv,
        BLINDED_FIELDNAMES,
        [row for row in ordered if row["split"] == "test"],
    )

    split_counts = {
        split: sum(row["split"] == split for row in ordered)
        for split in ("train", "validation", "test")
    }
    class_counts = {
        split: {
            diagnosis: sum(
                row["split"] == split and row["diagnosis"] == diagnosis
                for row in ordered
            )
            for diagnosis in sorted(VALID_DIAGNOSES)
        }
        for split in ("train", "validation", "test")
    }
    lock = {
        "class_counts": class_counts,
        "seed": seed,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256_file(source_manifest),
        "split_counts": split_counts,
        "split_csv": str(split_csv),
        "split_sha256": sha256_file(split_csv),
        "subjects": len(ordered),
    }
    lock_json.parent.mkdir(parents=True, exist_ok=True)
    lock_json.write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )


def verify_locked_split(split_csv: Path, lock_json: Path) -> None:
    lock = json.loads(lock_json.read_text(encoding="ascii"))
    actual = sha256_file(split_csv)
    if actual != lock["split_sha256"]:
        raise ValueError(
            f"Split checksum mismatch: expected {lock['split_sha256']}, got {actual}"
        )


def main(
    source_manifest: Path,
    split_csv: Path,
    lock_json: Path,
    tuning_csv: Path,
    blinded_test_csv: Path,
    seed: int,
) -> None:
    with source_manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject_id", "diagnosis", "zalff_path"}
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Subject manifest is missing columns: " + ", ".join(missing))
        rows = make_split(reader, seed=seed)
    write_split_outputs(
        rows,
        source_manifest,
        split_csv,
        lock_json,
        tuning_csv,
        blinded_test_csv,
        seed=seed,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("lock_json", type=Path)
    parser.add_argument("tuning_csv", type=Path)
    parser.add_argument("blinded_test_csv", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(
        arguments.source_manifest,
        arguments.split_csv,
        arguments.lock_json,
        arguments.tuning_csv,
        arguments.blinded_test_csv,
        arguments.seed,
    )
