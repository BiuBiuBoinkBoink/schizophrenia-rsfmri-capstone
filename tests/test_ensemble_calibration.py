from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.evaluation import calibrate_probability_ensemble


def test_ensemble_calibration_selects_balanced_validation_threshold() -> None:
    result = calibrate_probability_ensemble(
        probability_runs=[
            [0.10, 0.40, 0.60, 0.90],
            [0.20, 0.30, 0.70, 0.80],
        ],
        targets=[0, 0, 1, 1],
    )

    assert result["selected_threshold"] == pytest.approx(0.5)
    assert result["ensemble_probabilities"] == pytest.approx([0.15, 0.35, 0.65, 0.85])
    assert result["calibrated_summary"]["balanced_accuracy"] == pytest.approx(1.0)
    assert result["calibrated_summary"]["f1"] == pytest.approx(1.0)
    assert result["uncalibrated_summary"]["roc_auc"] == pytest.approx(1.0)


def test_ensemble_calibration_rejects_inconsistent_run_lengths() -> None:
    with pytest.raises(ValueError, match="same number"):
        calibrate_probability_ensemble(
            probability_runs=[[0.1, 0.9], [0.2]],
            targets=[0, 1],
        )


def test_ensemble_calibration_cli_requires_validation_inputs() -> None:
    repository = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/calibrate_validation_ensemble.py", "--help"],
        cwd=repository,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--input" in result.stdout
    assert "--output" in result.stdout
