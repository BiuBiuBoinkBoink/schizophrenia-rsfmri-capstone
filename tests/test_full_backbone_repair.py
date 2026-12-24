from __future__ import annotations

from pathlib import Path
import sys

import yaml


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from scripts.train import _model_settings


def test_model_settings_load_full_backbone_scope(tmp_path: Path) -> None:
    config = tmp_path / "repair.yaml"
    config.write_text(
        "model:\n"
        "  hidden_units: 128\n"
        "  dropout: 0.5\n"
        "  freeze_batch_norm_statistics: true\n"
        "  fine_tune_scope: full\n"
        "training:\n"
        "  batch_size: 4\n",
        encoding="ascii",
    )

    assert _model_settings(config) == (128, 0.5, True, "full", 4)


def test_repair_config_changes_only_proven_training_factors() -> None:
    base = yaml.safe_load(
        (REPOSITORY / "configs" / "production" / "base.yaml").read_text(
            encoding="ascii"
        )
    )
    repair = yaml.safe_load(
        (
            REPOSITORY
            / "configs"
            / "production"
            / "repair_full_backbone_lr1e-4_seed42.yaml"
        ).read_text(encoding="ascii")
    )

    assert repair["model"]["fine_tune_scope"] == "full"
    assert repair["training"]["fine_tune_learning_rate"] == 1e-4
    comparable = repair.copy()
    comparable["model"] = comparable["model"].copy()
    comparable["training"] = comparable["training"].copy()
    comparable["model"].pop("fine_tune_scope")
    comparable["training"]["fine_tune_learning_rate"] = base["training"][
        "fine_tune_learning_rate"
    ]
    comparable.pop("experiment")
    assert comparable == base
