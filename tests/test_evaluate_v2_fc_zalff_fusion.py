"""Check separate fold-internal selection of connectivity and zALFF features."""

import importlib

import numpy as np
import pytest


def implementation():
    try:
        return importlib.import_module("scripts.evaluate_v2_fc_zalff_fusion")
    except ModuleNotFoundError:
        pytest.fail("Fusion implementation is missing")


def test_fusion_keeps_one_selected_feature_from_each_modality() -> None:
    module = implementation()
    rng = np.random.default_rng(7)
    target = np.array([0, 1] * 12)
    features = rng.normal(size=(24, 6))
    features[:, 0] += target * 2
    features[:, 4] += target * 2
    model = module.fusion_model(
        seed=3, folds=3, fc_count=4, zalff_count=2,
        fc_k=1, zalff_k=1,
    )

    model.fit(features, target)
    transformed = model.best_estimator_.named_steps["modalities"].transform(features)

    assert transformed.shape == (24, 2)
    assert set(model.best_params_) == {"svm__C"}
    assert np.isfinite(model.decision_function(features)).all()


def test_fusion_requires_both_modalities() -> None:
    module = implementation()
    with pytest.raises(ValueError, match="feature counts"):
        module.fusion_model(seed=3, folds=3, fc_count=0, zalff_count=2)
