from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from capstone.evaluation import stratified_bootstrap_metrics
from scripts.evaluate_locked_test import (
    load_locked_test_rows,
    prepare_final_output_directory,
    verify_frozen_artifacts,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _release(tmp_path: Path) -> tuple[Path, Path]:
    release = tmp_path / "test_release.csv"
    with release.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("subject_id", "diagnosis", "split", "zalff_path"),
            lineterminator="\n",
        )
        writer.writeheader()
        for index in range(15):
            writer.writerow(
                {
                    "subject_id": f"T{index:02d}",
                    "diagnosis": "healthy_control" if index < 8 else "schizophrenia",
                    "split": "test",
                    "zalff_path": f"data/zalff/T{index:02d}.nii",
                }
            )
    tuning = tmp_path / "tuning.csv"
    tuning.write_text(
        "subject_id,diagnosis,split,zalff_path\nA1,healthy_control,train,a.nii\n",
        encoding="ascii",
    )
    return release, tuning


def test_locked_test_rows_require_fifteen_unique_nonoverlapping_subjects(tmp_path: Path) -> None:
    release, tuning = _release(tmp_path)

    rows = load_locked_test_rows(release, tuning)

    assert len(rows) == 15
    assert {row.label for row in rows} == {0, 1}
    assert {row.split for row in rows} == {"test"}

    tuning.write_text(
        tuning.read_text(encoding="ascii")
        + "T00,healthy_control,validation,data/zalff/T00.nii\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="overlap"):
        load_locked_test_rows(release, tuning)


def test_final_output_directory_cannot_be_reused(tmp_path: Path) -> None:
    output = tmp_path / "final"
    prepare_final_output_directory(output)

    with pytest.raises(FileExistsError):
        prepare_final_output_directory(output)


def test_frozen_artifacts_reject_changed_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"model")
    config = tmp_path / "config.yaml"
    config.write_text("model: {}\n", encoding="ascii")
    evaluation_code = tmp_path / "evaluate.py"
    evaluation_code.write_text("print('ok')\n", encoding="ascii")
    freeze = tmp_path / "freeze.json"
    freeze.write_text(
        json.dumps(
            {
                "status": "frozen",
                "checkpoint_artifacts": [{"path": str(checkpoint), "sha256": _sha256(checkpoint)}],
                "configuration_artifacts": [{"path": str(config), "sha256": _sha256(config)}],
                "evaluation_code_sha256": _sha256(evaluation_code),
            }
        )
        + "\n",
        encoding="ascii",
    )
    checkpoint.write_bytes(b"changed")

    with pytest.raises(ValueError, match="checkpoint checksum"):
        verify_frozen_artifacts(
            freeze=freeze,
            checkpoints=[checkpoint],
            configs=[config],
            evaluation_code=evaluation_code,
        )


def test_stratified_bootstrap_is_deterministic_and_keeps_both_classes() -> None:
    first = stratified_bootstrap_metrics(
        probabilities=[0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
        targets=[0, 0, 0, 1, 1, 1],
        threshold=0.5,
        repetitions=20,
        seed=42,
    )
    second = stratified_bootstrap_metrics(
        probabilities=[0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
        targets=[0, 0, 0, 1, 1, 1],
        threshold=0.5,
        repetitions=20,
        seed=42,
    )

    assert first == second
    assert len(first) == 20
    assert all(item["roc_auc"] == pytest.approx(1.0) for item in first)


def test_locked_test_evaluator_cli_exposes_freeze_and_output() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/evaluate_locked_test.py", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--freeze" in result.stdout
    assert "--test-release" in result.stdout
    assert "--output-directory" in result.stdout
