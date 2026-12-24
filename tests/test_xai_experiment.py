import torch

from xai.experiment import run_synthetic_validation
from xai.synthetic import make_synthetic_dataset


def test_synthetic_dataset_is_deterministic_and_balanced() -> None:
    first = make_synthetic_dataset(count=12, size=16, seed=42)
    second = make_synthetic_dataset(count=12, size=16, seed=42)

    for first_value, second_value in zip(first, second):
        assert torch.equal(first_value, second_value)
    _, labels, masks = first
    assert int(labels.sum()) == 6
    assert torch.count_nonzero(masks[labels == 0]) == 0
    assert torch.count_nonzero(masks[labels == 1]) > 0


def test_synthetic_validation_meets_accuracy_and_localisation_thresholds() -> None:
    model, metrics, sample, mask = run_synthetic_validation(seed=42)

    assert model.training is False
    assert metrics["synthetic_test_accuracy"] >= 0.90
    assert metrics["gradcam_inside_outside_density_ratio"] >= 3.0
    assert metrics["gradcam_target_class"] == 1
    assert sample.shape == mask.shape == (1, 1, 16, 16, 16)
