from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from scripts.build_experiment_matrix import build_experiment_matrix


ROOT = Path(__file__).resolve().parents[1]


def _base_config(path: Path) -> Path:
    path.write_text(
        "project:\n"
        "  name: test-production\n"
        "model:\n"
        "  architecture: medicalnet_resnet18_3d\n"
        "  hidden_units: 128\n"
        "  dropout: 0.5\n"
        "  freeze_batch_norm_statistics: true\n"
        "training:\n"
        "  head_learning_rate: 0.001\n"
        "  fine_tune_learning_rate: 0.00005\n"
        "  batch_size: 4\n"
        "  head_maximum_epochs: 30\n"
        "  fine_tune_maximum_epochs: 50\n"
        "  early_stopping_patience: 5\n"
        "  minimum_validation_loss_improvement: 0.0001\n"
        "  weight_decay: 0.00001\n"
        "  classification_threshold: 0.5\n",
        encoding="ascii",
    )
    return path


def _gate(path: Path, selected_path: str) -> Path:
    path.write_text(
        json.dumps({"selected_path": selected_path}) + "\n",
        encoding="ascii",
    )
    return path


def test_reduced_matrix_builds_three_initial_jobs_then_two_confirmations(
    tmp_path: Path,
) -> None:
    base = _base_config(tmp_path / "base.yaml")
    gate = _gate(tmp_path / "pilot_gate.json", "reduced")
    matrix = tmp_path / "experiment_matrix.csv"
    generated = tmp_path / "generated"

    initial = build_experiment_matrix(
        base_config=base,
        pilot_gate=gate,
        output=matrix,
        config_directory=generated,
        stage="learning_rate",
    )

    assert len(initial) == 3
    assert {row["seed"] for row in initial} == {"42"}
    assert {float(row["candidate_value"]) for row in initial} == {
        1e-4,
        5e-5,
        1e-5,
    }
    assert len({row["run_id"] for row in initial}) == 3
    assert all("learning_rate" in row["run_id"] for row in initial)
    assert all("seed42" in row["run_id"] for row in initial)
    assert all("test" not in row["tuning_manifest"].lower() for row in initial)
    for row in initial:
        config = yaml.safe_load(Path(row["config_path"]).read_text(encoding="ascii"))
        assert config["training"]["batch_size"] == 4
        assert config["model"]["dropout"] == pytest.approx(0.5)
        assert config["training"]["fine_tune_learning_rate"] == pytest.approx(
            float(row["candidate_value"])
        )

    selection = tmp_path / "initial_selection.json"
    selection.write_text(
        json.dumps(
            {
                "selected_candidate_name": "fine_tune_learning_rate",
                "selected_candidate_value": 5e-5,
            }
        )
        + "\n",
        encoding="ascii",
    )
    combined = build_experiment_matrix(
        base_config=base,
        pilot_gate=gate,
        output=matrix,
        config_directory=generated,
        stage="confirmation",
        previous_selection=selection,
    )
    assert len(combined) == 5
    confirmations = [row for row in combined if row["stage"] == "confirmation"]
    assert {row["seed"] for row in confirmations} == {"123", "2026"}
    assert {float(row["candidate_value"]) for row in confirmations} == {5e-5}

    with pytest.raises(ValueError, match="already contains confirmation"):
        build_experiment_matrix(
            base_config=base,
            pilot_gate=gate,
            output=matrix,
            config_directory=generated,
            stage="confirmation",
            previous_selection=selection,
        )


def test_full_matrix_generates_only_the_allowed_first_stage(tmp_path: Path) -> None:
    rows = build_experiment_matrix(
        base_config=_base_config(tmp_path / "base.yaml"),
        pilot_gate=_gate(tmp_path / "pilot_gate.json", "full"),
        output=tmp_path / "experiment_matrix.csv",
        config_directory=tmp_path / "generated",
        stage="learning_rate",
    )
    assert len(rows) == 9
    assert {row["seed"] for row in rows} == {"42", "123", "2026"}
    assert {row["stage"] for row in rows} == {"learning_rate"}

    with pytest.raises(ValueError, match="previous selection"):
        build_experiment_matrix(
            base_config=tmp_path / "base.yaml",
            pilot_gate=tmp_path / "pilot_gate.json",
            output=tmp_path / "later.csv",
            config_directory=tmp_path / "later-generated",
            stage="batch_size",
        )


def test_matrix_csv_contains_no_test_set_input(tmp_path: Path) -> None:
    matrix = tmp_path / "experiment_matrix.csv"
    build_experiment_matrix(
        base_config=_base_config(tmp_path / "base.yaml"),
        pilot_gate=_gate(tmp_path / "pilot_gate.json", "reduced"),
        output=matrix,
        config_directory=tmp_path / "generated",
        stage="learning_rate",
    )
    with matrix.open(newline="", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert all(row["tuning_manifest"] == "metadata/split_seed42_tuning_hpc.csv" for row in rows)
    assert "split_seed42.csv" not in matrix.read_text(encoding="ascii")


def test_production_launcher_is_reproducible_and_test_blind() -> None:
    config = yaml.safe_load(
        (ROOT / "configs" / "production" / "base.yaml").read_text(encoding="ascii")
    )
    assert config["training"]["head_maximum_epochs"] == 30
    assert config["training"]["fine_tune_maximum_epochs"] == 50
    assert config["training"]["batch_size"] == 4
    assert config["model"]["dropout"] == pytest.approx(0.5)

    batch = (ROOT / "slurm" / "train.sbatch").read_text(encoding="ascii")
    assert 'export CUBLAS_WORKSPACE_CONFIG=":4096:8"' in batch
    assert 'PYTHON_BIN="${HOME}/.conda/envs/capstone-cp2/bin/python"' in batch
    assert 'CONFIG_PATH="${1:?' in batch
    assert 'RUN_ID="${2:?' in batch
    assert 'SEED="${3:?' in batch
    assert "RUN_DIRECTORY_EXISTS" in batch
    assert "metadata/split_seed42_tuning_hpc.csv" in batch
    assert "metadata/split_seed42_tuning.lock.json" in batch
    assert "if [[ -e metadata/split_seed42.csv ]]" in batch
    assert "--tuning-manifest metadata/split_seed42.csv" not in batch
    assert "scripts/verify_medicalnet_weight.py" in batch
    assert "torch.cuda.is_available()" in batch
