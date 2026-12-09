"""Egyszerű 4 blokkos 1D konvolúciós neurális háló (CNN) EKG osztályozáshoz."""

import torch
from torch import nn


def _conv_block(in_channels: int, out_channels: int, kernel_size: int) -> nn.Sequential:
    """Egy konvolúciós blokk: Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d(2)."""
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(kernel_size=2),
    )


class SimpleEcgCNN(nn.Module):
    """4 blokkos 1D CNN egyvezetékes EKG jelek 4 osztályba sorolásához.

    Bemenet alakja: `[B, 1, L]`
    Kimenet alakja: `[B, num_classes]` (nyers logitok).
    """

    def __init__(self, num_classes: int = 4, dropout: float = 0.3) -> None:
        """Inicializálja az 1D CNN rétegeit.

        Args:
            num_classes: Kimeneti osztályok száma (> 0).
            dropout: Dropout arány a lineáris réteg előtt (`0.0 <= dropout < 1.0`).

        Raises:
            ValueError: Ha `num_classes <= 0` vagy `dropout` tartományon kívüli.
        """
        super().__init__()
        if num_classes <= 0:
            raise ValueError("A num_classes értékének pozitívnak kell lennie.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("A dropout értékének [0.0, 1.0) közé kell esnie.")

        self.features = nn.Sequential(
            _conv_block(1, 32, kernel_size=7),
            _conv_block(32, 64, kernel_size=5),
            _conv_block(64, 128, kernel_size=5),
            _conv_block(128, 256, kernel_size=3),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Előrecsatolás: `[B, 1, L]` -> `[B, num_classes]` logitok."""
        return self.classifier(self.features(x))
