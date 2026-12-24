from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.evaluation import select_balanced_training_rows


def test_select_balanced_training_rows_uses_four_examples_per_class() -> None:
    rows = [
        SimpleNamespace(subject_id=f"C{index}", label=0, split="train")
        for index in range(5)
    ] + [
        SimpleNamespace(subject_id=f"S{index}", label=1, split="train")
        for index in range(4)
    ] + [SimpleNamespace(subject_id="V0", label=1, split="validation")]

    selected = select_balanced_training_rows(rows, per_class=4)

    assert len(selected) == 8
    assert [row.label for row in selected].count(0) == 4
    assert [row.label for row in selected].count(1) == 4
    assert all(row.split == "train" for row in selected)


def test_select_balanced_training_rows_rejects_insufficient_class() -> None:
    rows = [SimpleNamespace(subject_id="C0", label=0, split="train")]

    with pytest.raises(ValueError, match="examples per class"):
        select_balanced_training_rows(rows, per_class=4)


def test_tiny_overfit_cli_and_launcher_remain_training_only() -> None:
    repository = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/run_tiny_overfit.py", "--help"],
        cwd=repository,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--tuning-manifest" in result.stdout
    assert "--output" in result.stdout

    launcher = (repository / "slurm" / "tiny_overfit.sbatch").read_text(
        encoding="ascii"
    )
    assert "metadata/split_seed42_tuning_hpc.csv" in launcher
    assert "--tuning-manifest metadata/split_seed42.csv" not in launcher
    assert "FULL_LABELLED_SPLIT_PRESENT" in launcher
