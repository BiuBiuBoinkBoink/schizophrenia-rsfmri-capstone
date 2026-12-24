"""Checks for the frozen-feature diagnostic summary and probe."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_v2_features import frozen_feature_probe, representation_summary


def test_representation_summary_detects_constant_channel() -> None:
    features = np.asarray([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    result = representation_summary(features)
    assert result["subjects"] == 3
    assert result["channels"] == 2
    assert result["near_constant_channels"] == 1
    assert result["median_channel_std"] > 0


def test_frozen_probe_scores_separable_data() -> None:
    rng = np.random.default_rng(42)
    train_targets = np.asarray([0, 1] * 20)
    validation_targets = np.asarray([0, 1] * 5)
    train_features = np.column_stack(
        [train_targets * 3.0 + rng.normal(0, 0.1, len(train_targets)),
         rng.normal(0, 1, len(train_targets))]
    )
    validation_features = np.column_stack(
        [validation_targets * 3.0 + rng.normal(0, 0.1, len(validation_targets)),
         rng.normal(0, 1, len(validation_targets))]
    )
    result = frozen_feature_probe(
        train_features, train_targets, validation_features, validation_targets
    )
    assert len(result["repeat_metrics"]) == 3
    assert result["mean_outer_auc"] > 0.95
    assert result["validation_metrics"]["roc_auc"] > 0.95
