from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.evaluation import collect_probabilities, summarise_probabilities


def test_probability_summary_reports_discrimination_and_confusion() -> None:
    summary = summarise_probabilities(
        probabilities=[0.10, 0.20, 0.80, 0.90],
        targets=[0, 0, 1, 1],
        threshold=0.5,
    )

    assert summary["roc_auc"] == pytest.approx(1.0)
    assert summary["accuracy"] == pytest.approx(1.0)
    assert summary["f1"] == pytest.approx(1.0)
    assert summary["true_negative"] == 2
    assert summary["true_positive"] == 2
    assert summary["predicted_positive"] == 2


def test_probability_summary_exposes_constant_negative_prediction() -> None:
    summary = summarise_probabilities(
        probabilities=[0.49, 0.49, 0.49, 0.49],
        targets=[0, 0, 1, 1],
        threshold=0.5,
    )

    assert summary["roc_auc"] == pytest.approx(0.5)
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["f1"] == pytest.approx(0.0)
    assert summary["probability_std"] == pytest.approx(0.0)
    assert summary["predicted_positive"] == 0


def test_probability_summary_rejects_single_class_targets() -> None:
    with pytest.raises(ValueError, match="both classes"):
        summarise_probabilities(
            probabilities=[0.1, 0.2],
            targets=[0, 0],
            threshold=0.5,
        )


def test_collect_probabilities_uses_sigmoid_without_changing_order() -> None:
    inputs = torch.tensor([[-2.0], [0.0], [2.0]], dtype=torch.float32)
    targets = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)

    probabilities, collected_targets = collect_probabilities(
        nn.Identity(),
        loader,
        torch.device("cpu"),
    )

    assert probabilities == pytest.approx(torch.sigmoid(inputs.reshape(-1)).tolist())
    assert collected_targets == [0, 1, 1]


def test_validation_diagnostic_cli_exposes_required_inputs() -> None:
    repository = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "scripts/diagnose_validation_predictions.py",
            "--help",
        ],
        cwd=repository,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--tuning-manifest" in result.stdout
    assert "--checkpoint" in result.stdout
    assert "--output" in result.stdout
    assert "--split" in result.stdout


def test_validation_diagnostic_launcher_uses_only_blinded_tuning_manifest() -> None:
    repository = Path(__file__).resolve().parents[1]
    launcher = (repository / "slurm" / "diagnose_validation.sbatch").read_text(
        encoding="ascii"
    )

    assert "metadata/split_seed42_tuning_hpc.csv" in launcher
    assert "--tuning-manifest metadata/split_seed42.csv" not in launcher
    assert "FULL_LABELLED_SPLIT_PRESENT" in launcher
    assert "scripts/diagnose_validation_predictions.py" in launcher
    assert launcher.count("--checkpoint") == 3
