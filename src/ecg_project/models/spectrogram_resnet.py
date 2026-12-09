"""2D spektrogram konverzió és ImageNet-előtanított ResNet18 transfer learning modell."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def signal_to_spectrogram(
    x: torch.Tensor,
    fs: float = 300.0,
    n_fft: int = 256,
    hop_length: int = 16,
    win_length: int = 128,
    max_freq_hz: float = 45.0,
    image_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    """1D EKG jeltömböt 3 csatornás, normalizált 2D log-spektrogram képpé alakít.

    Args:
        x: `[B, 1, L]` alakú 1D EKG bemeneti tenzor.
        fs: Mintavételezési frekvencia Hz-ben (> 0).
        n_fft: FFT méret (> 0).
        hop_length: STFT lépésköz mintákban (> 0).
        win_length: Hann-ablak hossza mintákban (`0 < win_length <= n_fft`).
        max_freq_hz: Megtartott felső frekvenciahatár Hz-ben (> 0).
        image_size: Kimeneti kép `(magasság, szélesség)` mérete.

    Returns:
        `[B, 3, H, W]` alakú `torch.Tensor` (3 ismételt csatorna a 2D ResNet18 számára).

    Raises:
        ValueError: Ha a bemeneti dimenzió vagy bármely STFT/képparaméter érvénytelen.
    """
    if x.ndim != 3 or x.size(1) != 1:
        raise ValueError(f"A bemenet alakjának [B, 1, L]-nek kell lennie, kapott: {tuple(x.shape)}.")
    if fs <= 0.0:
        raise ValueError("Az fs értékének pozitívnak kell lennie.")
    if n_fft <= 0 or hop_length <= 0 or win_length <= 0 or win_length > n_fft:
        raise ValueError("Érvénytelen STFT paraméterek (n_fft, hop_length, win_length).")
    if max_freq_hz <= 0.0:
        raise ValueError("A max_freq_hz értékének pozitívnak kell lennie.")
    if len(image_size) != 2 or image_size[0] <= 0 or image_size[1] <= 0:
        raise ValueError("Az image_size két pozitív egész számból álló pár kell legyen.")

    signals = x.squeeze(1)
    window = torch.hann_window(win_length, device=x.device, dtype=x.dtype)
    stft = torch.stft(
        signals,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
    )
    mag = stft.abs()
    max_bin = max(1, min(mag.size(1), int(max_freq_hz / (fs / n_fft)) + 1))
    spec = torch.log1p(mag[:, :max_bin, :])

    mean = spec.mean(dim=(1, 2), keepdim=True)
    std = spec.std(dim=(1, 2), keepdim=True)
    spec = (spec - mean) / (std + 1e-6)

    resized = F.interpolate(
        spec.unsqueeze(1),
        size=image_size,
        mode="bilinear",
        align_corners=False,
    )
    return resized.repeat(1, 3, 1, 1)


class SpectrogramResNet18(nn.Module):
    """1D EKG jelből on-the-fly 2D spektrogramot készítő ImageNet ResNet18 osztályozó.

    Bemenet alakja: `[B, 1, L]` (pl. 9 mp @ 300 Hz -> `L = 2700`).
    Kimenet alakja: `[B, num_classes]` (nyers logitok).
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.3,
        fs: float = 300.0,
        image_size: tuple[int, int] = (128, 128),
    ) -> None:
        """Inicializálja a ResNet18 gerincet és az új osztályozó fejet.

        Args:
            num_classes: Kimeneti osztályok száma (> 0).
            pretrained: Ha `True`, ImageNet előtanított súlyokat tölt be.
            freeze_backbone: Ha `True`, kezdetben csak az `fc` osztályozó fej tanítható.
            dropout: Dropout arány a klasszifikációs fejben (`0.0 <= dropout < 1.0`).
            fs: EKG mintavételezési frekvencia Hz-ben (> 0).
            image_size: A ResNet18 bemeneti spektrogram mérete `(H, W)`.

        Raises:
            ValueError: Ha bármely hiperparaméter érvénytelen tartományba esik.
        """
        super().__init__()
        if num_classes <= 0:
            raise ValueError("A num_classes értékének pozitívnak kell lennie.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("A dropout értékének [0.0, 1.0) közé kell esnie.")
        if fs <= 0.0:
            raise ValueError("Az fs értékének pozitívnak kell lennie.")
        if len(image_size) != 2 or image_size[0] <= 0 or image_size[1] <= 0:
            raise ValueError("Az image_size két pozitív egész számból álló pár kell legyen.")

        self.fs = fs
        self.image_size = image_size

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        self.set_backbone_trainable(not freeze_backbone)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Befagyasztja vagy feloldja a ResNet18 gerincet; az `fc` fej mindig tanítható marad."""
        for param in self.backbone.parameters():
            param.requires_grad = trainable
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Előrecsatolás: `[B, 1, L]` -> 2D spektrogram `[B, 3, H, W]` -> `[B, num_classes]`."""
        spec = signal_to_spectrogram(x, fs=self.fs, image_size=self.image_size)
        return self.backbone(spec)
