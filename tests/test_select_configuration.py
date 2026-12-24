from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.select_configuration import select_configuration


FIELDS = (
    "run_id",
    "path",
    "stage",
    "candidate_name",
    "candidate_value",
    "seed",
    "config_path",
    "output_directory",
    "tuning_manifest",
    "tuning_lock",
)


def _matrix(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(candidate: str, seed: int) -> dict[str, str]:
    run_id = f"reduced_learning_rate_{candidate}_seed{seed}"
    return {
        "run_id": run_id,
        "path": "reduced",
        "stage": "learning_rate",
        "candidate_name": "fine_tune_learning_rate",
        "candidate_value": candidate,
        "seed": str(seed),
        "config_path": f"configs/{run_id}.yaml",
        "output_directory": f"runs/tuning/{run_id}",
        "tuning_manifest": "metadata/split_seed42_tuning_hpc.csv",
        "tuning_lock": "metadata/split_seed42_tuning.lock.json",
    }


def _artifacts(
    root: Path,
    row: dict[str, str],
    *,
    validation_f1: float,
    validation_loss: float,
    runtime_seconds: float,
) -> None:
    directory = root / row["run_id"]
    directory.mkdir(parents=True)
    checkpoint = directory / "fine_tune_best.pt"
    checkpoint.write_bytes(b"checkpoint")
    (directory / "epoch_metrics.csv").write_text(
        "stage,epoch,train_loss,validation_loss,validation_f1\n"
        f"fine_tune,1,0.7,{validation_loss},{validation_f1}\n",
        encoding="ascii",
    )
    (directory / "run_metadata.json").write_text(
        json.dumps(
            {
                "best_checkpoint": str(checkpoint),
                "best_validation_loss": validation_loss,
                "runtime_seconds": runtime_seconds,
                "peak_vram_bytes": 100,
                "seed": int(row["seed"]),
            }
        )
        + "\n",
        encoding="ascii",
    )


def test_selection_uses_f1_then_loss_then_cost_and_reports_all_candidates(
    tmp_path: Path,
) -> None:
    rows = [_row(value, seed) for value in ("0.0001", "0.00005") for seed in (42, 123)]
    matrix = _matrix(tmp_path / "matrix.csv", rows)
    runs = tmp_path / "runs"
    for row in rows:
        if row["candidate_value"] == "0.0001":
            _artifacts(runs, row, validation_f1=0.7, validation_loss=0.62, runtime_seconds=9.0)
        else:
            _artifacts(runs, row, validation_f1=0.7, validation_loss=0.60, runtime_seconds=20.0)

    output = tmp_path / "selection.json"
    result = select_configuration(
        matrix=matrix,
        runs_root=runs,
        output=output,
        expected_seeds=(42, 123),
    )
    assert result["selected_candidate_value"] == pytest.approx(5e-5)
    assert len(result["candidate_summaries"]) == 2
    assert all("validation_f1_mean" in item for item in result["candidate_summaries"])
    assert all("validation_f1_std" in item for item in result["candidate_summaries"])

    for row in rows:
        _artifacts_path = runs / row["run_id"] / "run_metadata.json"
        document = json.loads(_artifacts_path.read_text(encoding="ascii"))
        document["best_validation_loss"] = 0.60
        document["runtime_seconds"] = 5.0 if row["candidate_value"] == "0.0001" else 20.0
        _artifacts_path.write_text(json.dumps(document) + "\n", encoding="ascii")
        metrics = runs / row["run_id"] / "epoch_metrics.csv"
        metrics.write_text(
            "stage,epoch,train_loss,validation_loss,validation_f1\n"
            "fine_tune,1,0.7,0.6,0.7\n",
            encoding="ascii",
        )
    output.unlink()
    lower_cost = select_configuration(
        matrix=matrix,
        runs_root=runs,
        output=output,
        expected_seeds=(42, 123),
    )
    assert lower_cost["selected_candidate_value"] == pytest.approx(1e-4)


def test_selection_rejects_missing_seeds_and_nonfinite_metrics(tmp_path: Path) -> None:
    rows = [_row("0.00005", 42)]
    matrix = _matrix(tmp_path / "matrix.csv", rows)
    runs = tmp_path / "runs"
    _artifacts(runs, rows[0], validation_f1=0.5, validation_loss=0.7, runtime_seconds=10.0)

    with pytest.raises(ValueError, match="missing seeds"):
        select_configuration(
            matrix=matrix,
            runs_root=runs,
            output=tmp_path / "selection.json",
            expected_seeds=(42, 123),
        )

    metrics = runs / rows[0]["run_id"] / "epoch_metrics.csv"
    metrics.write_text(
        "stage,epoch,train_loss,validation_loss,validation_f1\n"
        "fine_tune,1,0.7,nan,0.5\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="non-finite"):
        select_configuration(
            matrix=matrix,
            runs_root=runs,
            output=tmp_path / "selection.json",
            expected_seeds=(42,),
        )
