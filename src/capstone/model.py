"""MedicalNet-compatible 3D ResNet-18 binary classifier.

The backbone follows Tencent MedicalNet commit
20f76aaab5cac8056eaf50b79ed97c09dbfbd3bd and its shortcut-A
ResNet-18 configuration. The segmentation head is replaced by a binary
classification head for the capstone experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as functional


def conv3x3x3(
    in_channels: int,
    out_channels: int,
    stride: int = 1,
    dilation: int = 1,
) -> nn.Conv3d:
    return nn.Conv3d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        dilation=dilation,
        bias=False,
    )


class DownsampleA(nn.Module):
    def __init__(self, out_channels: int, stride: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.stride = stride

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = functional.avg_pool3d(inputs, kernel_size=1, stride=self.stride)
        missing_channels = self.out_channels - output.shape[1]
        if missing_channels < 0:
            raise ValueError("Shortcut-A output has more channels than requested")
        if missing_channels == 0:
            return output
        padding = output.new_zeros(
            output.shape[0],
            missing_channels,
            output.shape[2],
            output.shape[3],
            output.shape[4],
        )
        return torch.cat((output, padding), dim=1)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        in_channels: int,
        channels: int,
        stride: int = 1,
        dilation: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = conv3x3x3(
            in_channels,
            channels,
            stride=stride,
            dilation=dilation,
        )
        self.bn1 = nn.BatchNorm3d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(channels, channels, dilation=dilation)
        self.bn2 = nn.BatchNorm3d(channels)
        self.downsample = downsample

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        output = self.relu(self.bn1(self.conv1(inputs)))
        output = self.bn2(self.conv2(output))
        if self.downsample is not None:
            residual = self.downsample(inputs)
        return self.relu(output + residual)


@dataclass(frozen=True)
class WeightLoadReport:
    loaded_keys: tuple[str, ...]
    ignored_keys: tuple[str, ...]
    missing_keys: tuple[str, ...]


class MedicalNetResNet18(nn.Module):
    def __init__(
        self,
        hidden_units: int = 128,
        dropout: float = 0.5,
        freeze_batch_norm_statistics: bool = True,
        fine_tune_scope: str = "layer4",
    ) -> None:
        super().__init__()
        if hidden_units <= 0:
            raise ValueError("hidden_units must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if fine_tune_scope not in {"layer4", "full"}:
            raise ValueError("fine_tune_scope must be layer4 or full")
        self.freeze_batch_norm_statistics = freeze_batch_norm_statistics
        self.fine_tune_scope = fine_tune_scope
        self.in_channels = 64
        self.conv1 = nn.Conv3d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, blocks=2)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, dilation=2)
        self.layer4 = self._make_layer(512, blocks=2, dilation=4)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Linear(512, hidden_units),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, 1),
        )
        self._initialise_weights()

    def _make_layer(
        self,
        channels: int,
        blocks: int,
        stride: int = 1,
        dilation: int = 1,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_channels != channels:
            downsample = DownsampleA(channels, stride)
        layers = [
            BasicBlock(
                self.in_channels,
                channels,
                stride=stride,
                dilation=dilation,
                downsample=downsample,
            )
        ]
        self.in_channels = channels
        layers.extend(
            BasicBlock(self.in_channels, channels, dilation=dilation)
            for _ in range(1, blocks)
        )
        return nn.Sequential(*layers)

    def _initialise_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.maxpool(self.relu(self.bn1(self.conv1(inputs))))
        output = self.layer1(output)
        output = self.layer2(output)
        output = self.layer3(output)
        return self.layer4(output)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(inputs)
        pooled = self.pool(features).flatten(1)
        return self.classifier(pooled)

    def set_training_stage(self, stage: str) -> None:
        if stage not in {"head", "fine_tune"}:
            raise ValueError(f"Unknown training stage: {stage}")
        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True
        if stage == "fine_tune":
            if self.fine_tune_scope == "full":
                for parameter in self.parameters():
                    parameter.requires_grad = True
            else:
                for parameter in self.layer4.parameters():
                    parameter.requires_grad = True

    def train(self, mode: bool = True) -> MedicalNetResNet18:
        super().train(mode)
        if mode and self.freeze_batch_norm_statistics:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm3d):
                    module.eval()
        return self


def medicalnet_resnet18(
    hidden_units: int = 128,
    dropout: float = 0.5,
    freeze_batch_norm_statistics: bool = True,
    fine_tune_scope: str = "layer4",
) -> MedicalNetResNet18:
    return MedicalNetResNet18(
        hidden_units=hidden_units,
        dropout=dropout,
        freeze_batch_norm_statistics=freeze_batch_norm_statistics,
        fine_tune_scope=fine_tune_scope,
    )


def load_medicalnet_weights(
    model: MedicalNetResNet18,
    checkpoint_path: Path,
) -> WeightLoadReport:
    raw = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
        state = raw["state_dict"]
    elif isinstance(raw, dict):
        state = raw
    else:
        raise ValueError("MedicalNet checkpoint does not contain a state dictionary")

    model_state = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    ignored: list[str] = []
    for source_key, value in state.items():
        key = source_key.removeprefix("module.")
        if key in model_state and model_state[key].shape == value.shape:
            compatible[key] = value
        else:
            ignored.append(key)
    if not compatible:
        raise ValueError("MedicalNet checkpoint contains no compatible backbone weights")
    model.load_state_dict(compatible, strict=False)
    missing = sorted(set(model_state) - set(compatible))
    return WeightLoadReport(
        loaded_keys=tuple(sorted(compatible)),
        ignored_keys=tuple(sorted(ignored)),
        missing_keys=tuple(missing),
    )
