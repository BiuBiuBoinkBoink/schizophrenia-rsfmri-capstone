from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_test_release import build_test_release


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path) -> dict[str, Path]:
    split = tmp_path / "split.csv"
    split_rows = []
    assignments = ["train"] * 68 + ["validation"] * 15 + ["test"] * 15
    for index, assignment in enumerate(assignments):
        split_rows.append(
            {
                "subject_id": f"A{index:08d}",
                "diagnosis": (
                    "healthy_control" if index % 2 == 0 else "schizophrenia"
                ),
                "split": assignment,
                "zalff_path": f"data/zalff/A{index:08d}.nii",
            }
        )
    with split.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=split_rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(split_rows)

    split_lock = tmp_path / "split.lock.json"
    split_lock.write_text(
        json.dumps({"split_sha256": _sha256(split)}, sort_keys=True) + "\n",
        encoding="ascii",
    )
    evaluation_code = tmp_path / "evaluate.py"
    evaluation_code.write_text("print('evaluate')\n", encoding="ascii")
    freeze = tmp_path / "final_freeze.json"
    freeze.write_text(
        json.dumps(
            {
                "status": "frozen",
                "created_at": "2026-11-20T12:00:00+00:00",
                "split_sha256": _sha256(split),
                "ensemble_size": 3,
                "checkpoint_artifacts": [
                    {"path": f"runs/seed{seed}/fine_tune_best.pt", "sha256": str(seed) * 64}
                    for seed in (1, 2, 3)
                ],
                "evaluation_code_sha256": _sha256(evaluation_code),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
    return {
        "evaluation_code": evaluation_code,
        "freeze": freeze,
        "output": tmp_path / "test_release.csv",
        "split": split,
        "split_lock": split_lock,
    }


def test_build_test_release_requires_frozen_matching_artifacts(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)

    output = build_test_release(**paths)

    with output.open(newline="", encoding="ascii") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert reader.fieldnames == ["subject_id", "diagnosis", "split", "zalff_path"]
    assert len(rows) == 15
    assert {row["split"] for row in rows} == {"test"}
    assert {row["diagnosis"] for row in rows} == {
        "healthy_control",
        "schizophrenia",
    }
    frozen_at = datetime.fromisoformat("2026-11-20T12:00:00+00:00")
    released_at = datetime.fromtimestamp(output.stat().st_mtime, tz=timezone.utc)
    assert released_at > frozen_at


def test_build_test_release_rejects_changed_evaluation_code(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    paths["evaluation_code"].write_bytes(b"changed after freeze")

    with pytest.raises(ValueError, match="checksum mismatch"):
        build_test_release(**paths)


def test_build_test_release_requires_frozen_ensemble_artifacts(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    document = json.loads(paths["freeze"].read_text(encoding="ascii"))
    document["checkpoint_artifacts"] = document["checkpoint_artifacts"][:1]
    paths["freeze"].write_text(json.dumps(document) + "\n", encoding="ascii")

    with pytest.raises(ValueError, match="checkpoint artifacts"):
        build_test_release(**paths)


def test_build_test_release_requires_existing_freeze(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    paths["freeze"].unlink()

    with pytest.raises(FileNotFoundError):
        build_test_release(**paths)
