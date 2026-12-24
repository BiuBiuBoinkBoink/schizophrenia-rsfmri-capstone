from pathlib import Path
import sys

import pytest
import torch
from torch import nn


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.model import load_medicalnet_weights, medicalnet_resnet18


def test_medicalnet_resnet18_returns_one_logit_and_fixed_head() -> None:
    model = medicalnet_resnet18(hidden_units=128, dropout=0.25)
    model.eval()

    with torch.no_grad():
        output = model(torch.zeros((1, 1, 32, 40, 32), dtype=torch.float32))

    assert output.shape == (1, 1)
    assert model.classifier[0].in_features == 512
    assert model.classifier[0].out_features == 128
    assert isinstance(model.classifier[1], nn.ReLU)
    assert isinstance(model.classifier[2], nn.Dropout)
    assert model.classifier[2].p == 0.25
    assert model.classifier[3].out_features == 1


def test_medicalnet_loader_accepts_module_prefix_and_ignores_segmentation_head(
    tmp_path: Path,
) -> None:
    model = medicalnet_resnet18()
    pretrained_conv = torch.full_like(model.conv1.weight, 0.125)
    checkpoint = {
        "state_dict": {
            "module.conv1.weight": pretrained_conv,
            "module.bn1.weight": torch.full_like(model.bn1.weight, 2.0),
            "module.conv_seg.0.weight": torch.ones((1, 1, 1, 1, 1)),
        }
    }
    path = tmp_path / "medicalnet.pth"
    torch.save(checkpoint, path)

    report = load_medicalnet_weights(model, path)

    assert torch.equal(model.conv1.weight, pretrained_conv)
    assert torch.equal(model.bn1.weight, torch.full_like(model.bn1.weight, 2.0))
    assert report.loaded_keys == ("bn1.weight", "conv1.weight")
    assert report.ignored_keys == ("conv_seg.0.weight",)


def test_training_stages_and_batch_norm_statistics_are_frozen() -> None:
    model = medicalnet_resnet18(freeze_batch_norm_statistics=True)

    model.set_training_stage("head")
    model.train()
    assert all(parameter.requires_grad for parameter in model.classifier.parameters())
    assert not any(parameter.requires_grad for parameter in model.layer4.parameters())
    assert not any(
        module.training for module in model.modules() if isinstance(module, nn.BatchNorm3d)
    )

    model.set_training_stage("fine_tune")
    model.train()
    assert all(parameter.requires_grad for parameter in model.classifier.parameters())
    assert all(parameter.requires_grad for parameter in model.layer4.parameters())
    assert not any(parameter.requires_grad for parameter in model.layer3.parameters())
    assert not any(
        module.training for module in model.modules() if isinstance(module, nn.BatchNorm3d)
    )


def test_full_backbone_scope_unfreezes_every_parameter_for_fine_tuning() -> None:
    model = medicalnet_resnet18(fine_tune_scope="full")

    model.set_training_stage("head")
    assert all(parameter.requires_grad for parameter in model.classifier.parameters())
    assert not any(parameter.requires_grad for parameter in model.layer1.parameters())

    model.set_training_stage("fine_tune")
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_invalid_fine_tune_scope_is_rejected() -> None:
    with pytest.raises(ValueError, match="fine_tune_scope"):
        medicalnet_resnet18(fine_tune_scope="unknown")
