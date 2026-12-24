"""BatchNorm adaptation must use no gradients or parameter updates."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_v2_batchnorm import adapt_batchnorm_statistics


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(1, 1, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm3d(1)
        self.dropout = nn.Dropout3d(p=0.5)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.bn(self.conv(inputs)))


def test_adaptation_changes_only_batchnorm_running_statistics() -> None:
    model = TinyModel()
    with torch.no_grad():
        model.conv.weight.fill_(1.0)
    original_weight = model.conv.weight.detach().clone()
    inputs = torch.full((4, 1, 2, 2, 2), 2.0)
    count = adapt_batchnorm_statistics(model, inputs, torch.device("cpu"), 2)
    assert count == 1
    assert torch.allclose(model.bn.running_mean, torch.tensor([2.0]))
    assert torch.equal(model.conv.weight, original_weight)
    assert not model.bn.training
    assert not model.dropout.training
    assert model.conv.weight.grad is None
