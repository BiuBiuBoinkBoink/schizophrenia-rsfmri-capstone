import torch
from torch import nn

from xai.gradcam import generate_gradcam
from xai.model import Tiny3DClassifier


class LocalSignalModel(nn.Module):
    def __init__(self, zero_weights: bool = False) -> None:
        super().__init__()
        self.target = nn.Conv3d(1, 1, kernel_size=1, bias=False)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.target.weight.fill_(0.0 if zero_weights else 1.0)
            self.classifier.weight.copy_(torch.tensor([[-1.0], [1.0]]))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = torch.relu(self.target(value))
        return self.classifier(self.pool(value).flatten(1))


class BinaryLocalSignalModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.target = nn.Conv3d(1, 1, kernel_size=1, bias=False)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.target.weight.fill_(1.0)
            self.classifier.weight.fill_(1.0)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = torch.relu(self.target(value))
        return self.classifier(self.pool(value).flatten(1))


def test_tiny_classifier_returns_two_logits() -> None:
    model = Tiny3DClassifier(num_classes=2)
    logits = model(torch.zeros((3, 1, 16, 16, 16)))
    assert logits.shape == (3, 2)


def test_gradcam_is_finite_normalised_and_matches_input_shape() -> None:
    model = LocalSignalModel()
    volume = torch.zeros((1, 1, 8, 8, 8))
    volume[:, :, 2:5, 2:5, 2:5] = 3.0

    heatmap, predicted_class, logits = generate_gradcam(
        model,
        volume,
        target_layer=model.target,
        target_class=1,
    )

    assert heatmap.shape == (8, 8, 8)
    assert torch.isfinite(heatmap).all()
    assert float(heatmap.min()) == 0.0
    assert float(heatmap.max()) == 1.0
    assert predicted_class == 1
    assert logits.shape == (1, 2)
    assert float(heatmap[3, 3, 3]) > float(heatmap[0, 0, 0])


def test_gradcam_constant_map_returns_finite_zeros() -> None:
    model = LocalSignalModel(zero_weights=True)
    volume = torch.ones((1, 1, 4, 4, 4))

    heatmap, _, _ = generate_gradcam(
        model,
        volume,
        target_layer=model.target,
        target_class=1,
    )

    assert torch.isfinite(heatmap).all()
    assert torch.count_nonzero(heatmap) == 0


def test_gradcam_supports_single_logit_binary_classifier() -> None:
    model = BinaryLocalSignalModel()
    volume = torch.zeros((1, 1, 8, 8, 8))
    volume[:, :, 2:5, 2:5, 2:5] = 3.0

    heatmap, predicted_class, logits = generate_gradcam(
        model,
        volume,
        target_layer=model.target,
        target_class=1,
        decision_threshold=0.5,
    )

    assert heatmap.shape == (8, 8, 8)
    assert torch.isfinite(heatmap).all()
    assert predicted_class == 1
    assert logits.shape == (1, 1)
    assert float(heatmap[3, 3, 3]) > float(heatmap[0, 0, 0])


def test_binary_gradcam_can_explain_negative_class() -> None:
    model = BinaryLocalSignalModel()
    volume = -torch.ones((1, 1, 4, 4, 4))

    heatmap, predicted_class, _ = generate_gradcam(
        model,
        volume,
        target_layer=model.target,
        target_class=0,
        decision_threshold=0.6,
    )

    assert predicted_class == 0
    assert torch.isfinite(heatmap).all()
