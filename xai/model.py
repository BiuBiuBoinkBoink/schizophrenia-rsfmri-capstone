import torch
from torch import nn


class Tiny3DClassifier(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool3d(kernel_size=2),
            nn.Conv3d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Linear(16, num_classes)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.features(value)
        value = self.pool(value).flatten(1)
        return self.classifier(value)
