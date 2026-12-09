"""1D ResNet + BiGRU hibrid neurális háló egyvezetékes EKG osztályozáshoz."""

import torch
from torch import nn


class ResidualBlock1D(nn.Module):
    """Egyszerű 1D reziduális blokk két konvolúcióval és skip kapcsolattal.

    Bemenet alakja: `[B, in_channels, L]`
    Kimenet alakja: `[B, out_channels, ceil(L / stride)]`
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.0,
    ) -> None:
        """Inicializálja a reziduális blokk rétegeit.

        Args:
            in_channels: Bemeneti csatornák száma.
            out_channels: Kimeneti csatornák száma.
            kernel_size: Páratlan konvolúciós magméret.
            stride: Első konvolúció lépésköze (lefelé mintavételezéshez > 1).
            dropout: Dropout arány a két konvolúció között.
        """
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride == 1 and in_channels == out_channels:
            self.shortcut: nn.Module = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Előrecsatolás: `ReLU(main(x) + shortcut(x))`."""
        main = self.dropout(self.relu(self.bn1(self.conv1(x))))
        main = self.bn2(self.conv2(main))
        return self.relu(main + self.shortcut(x))


class ResNetBiGRU(nn.Module):
    """1D ResNet jellemzőkinyerő + kétirányú GRU szekvenciamodell EKG osztályozáshoz.

    Bemenet alakja: `[B, 1, L]` (pl. 9 mp @ 300 Hz -> `L = 2700`)
    Kimenet alakja: `[B, num_classes]` (nyers logitok).
    """

    def __init__(
        self,
        num_classes: int = 4,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        """Inicializálja a 1D ResNet + BiGRU rétegeit.

        Args:
            num_classes: Kimeneti osztályok száma (> 0).
            gru_hidden: Egy irányú GRU rejtett dimenziója (> 0).
            gru_layers: Egymásra épített BiGRU rétegek száma (> 0).
            dropout: Dropout arány (`0.0 <= dropout < 1.0`).

        Raises:
            ValueError: Ha bármely hiperparaméter érvénytelen tartományba esik.
        """
        super().__init__()
        if num_classes <= 0:
            raise ValueError("A num_classes értékének pozitívnak kell lennie.")
        if gru_hidden <= 0:
            raise ValueError("A gru_hidden értékének pozitívnak kell lennie.")
        if gru_layers <= 0:
            raise ValueError("A gru_layers értékének pozitívnak kell lennie.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("A dropout értékének [0.0, 1.0) közé kell esnie.")

        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        block_dropout = dropout * 0.5
        self.encoder = nn.Sequential(
            ResidualBlock1D(32, 64, kernel_size=7, stride=2, dropout=block_dropout),
            ResidualBlock1D(64, 128, kernel_size=7, stride=2, dropout=block_dropout),
            ResidualBlock1D(128, 128, kernel_size=7, stride=2, dropout=block_dropout),
            ResidualBlock1D(128, 256, kernel_size=7, stride=2, dropout=block_dropout),
        )

        self.gru = nn.GRU(
            input_size=256,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_hidden * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Előrecsatolás: `[B, 1, L]` -> `[B, num_classes]` logitok."""
        features = self.encoder(self.stem(x))
        seq, _ = self.gru(features.transpose(1, 2))
        pooled = torch.cat([seq.mean(dim=1), seq.max(dim=1).values], dim=1)
        return self.classifier(pooled)
