"""Release locked test labels after the final model freeze gate."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_checksum(
    *,
    label: str,
    path: Path,
    expected: object,
) -> None:
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"Freeze artifact contains no valid {label} checksum")
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(
            f"{label} checksum mismatch: expected {expected}, got {actual}"
        )


def build_test_release(
    *,
    freeze: Path,
    split: Path,
    split_lock: Path,
    evaluation_code: Path,
    output: Path,
) -> Path:
    freeze = Path(freeze)
    split = Path(split)
    split_lock = Path(split_lock)
    evaluation_code = Path(evaluation_code)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Test release already exists: {output}")

    freeze_document = json.loads(freeze.read_text(encoding="ascii"))
    if freeze_document.get("status") != "frozen":
        raise ValueError("Freeze artifact status must be frozen")
    try:
        frozen_at = datetime.fromisoformat(str(freeze_document["created_at"]))
    except (KeyError, ValueError) as error:
        raise ValueError("Freeze artifact contains no valid creation time") from error
    if frozen_at.tzinfo is None or frozen_at >= datetime.now(timezone.utc):
        raise ValueError("Freeze creation time must precede test release")
    ensemble_size = freeze_document.get("ensemble_size")
    checkpoint_artifacts = freeze_document.get("checkpoint_artifacts")
    if (
        not isinstance(ensemble_size, int)
        or ensemble_size <= 0
        or not isinstance(checkpoint_artifacts, list)
        or len(checkpoint_artifacts) != ensemble_size
        or any(
            not isinstance(item, dict)
            or not isinstance(item.get("path"), str)
            or not item["path"]
            or not isinstance(item.get("sha256"), str)
            or len(item["sha256"]) != 64
            for item in checkpoint_artifacts
        )
    ):
        raise ValueError("Freeze checkpoint artifacts do not match the ensemble")
    split_lock_document = json.loads(split_lock.read_text(encoding="ascii"))
    locked_split_checksum = split_lock_document.get("split_sha256")
    _require_checksum(
        label="split",
        path=split,
        expected=locked_split_checksum,
    )
    if freeze_document.get("split_sha256") != locked_split_checksum:
        raise ValueError("Freeze split checksum mismatch")
    _require_checksum(
        label="evaluation code",
        path=evaluation_code,
        expected=freeze_document.get("evaluation_code_sha256"),
    )

    test_rows: list[dict[str, str]] = []
    seen: set[str] = set()
    with split.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject_id", "diagnosis", "split", "zalff_path"}
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Locked split is missing columns: " + ", ".join(missing))
        for raw in reader:
            if raw["split"].strip() != "test":
                continue
            subject_id = raw["subject_id"].strip().upper()
            diagnosis = raw["diagnosis"].strip()
            if not subject_id or subject_id in seen:
                raise ValueError(f"Duplicate or missing test subject: {subject_id}")
            if diagnosis not in {"healthy_control", "schizophrenia"}:
                raise ValueError(f"Unsupported diagnosis for {subject_id}: {diagnosis}")
            seen.add(subject_id)
            test_rows.append(
                {
                    "subject_id": subject_id,
                    "diagnosis": diagnosis,
                    "split": "test",
                    "zalff_path": f"data/zalff/{subject_id}.nii",
                }
            )
    if len(test_rows) != 15:
        raise ValueError(f"Expected 15 locked test subjects, found {len(test_rows)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("subject_id", "diagnosis", "split", "zalff_path"),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(sorted(test_rows, key=lambda row: row["subject_id"]))
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--evaluation-code", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(build_test_release(**vars(arguments)))
