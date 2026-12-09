"""Offline egységtesztek a 2D spektrogram + ResNet18 transfer learning modulhoz."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from ecg_project.models.spectrogram_resnet import SpectrogramResNet18, signal_to_spectrogram
from ecg_project.training.trainer import CachedEcgDataset, fit_model, set_seed


def test_signal_to_spectrogram_shape_dtype_and_finite() -> None:
    x = torch.randn(2, 1, 2700, dtype=torch.float32)

    spec = signal_to_spectrogram(x, fs=300.0, image_size=(128, 128))

    assert spec.shape == (2, 3, 128, 128)
    assert spec.dtype == torch.float32
    assert torch.isfinite(spec).all()


@pytest.mark.parametrize(
    "bad_input",
    [
        torch.randn(2700, dtype=torch.float32),
        torch.randn(2, 2700, dtype=torch.float32),
        torch.randn(2, 2, 2700, dtype=torch.float32),
        torch.randn(2, 1, 1, 2700, dtype=torch.float32),
    ],
)
def test_signal_to_spectrogram_invalid_ndim_raises(bad_input: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        signal_to_spectrogram(bad_input)


def test_spectrogram_resnet18_forward_shape_and_dtype() -> None:
    model = SpectrogramResNet18(num_classes=4, pretrained=False, dropout=0.3)
    x = torch.randn(2, 1, 2700, dtype=torch.float32)

    logits = model(x)

    assert logits.shape == (2, 4)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_classes": 0},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"fs": 0.0},
        {"fs": -300.0},
        {"image_size": (0, 128)},
    ],
)
def test_spectrogram_resnet18_invalid_args_raise(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SpectrogramResNet18(pretrained=False, **kwargs)  # type: ignore[arg-type]


def test_spectrogram_resnet18_freeze_and_unfreeze_backbone() -> None:
    model = SpectrogramResNet18(num_classes=4, pretrained=False, freeze_backbone=True)

    fc_param_ids = {id(p) for p in model.backbone.fc.parameters()}
    assert len(fc_param_ids) > 0

    for param in model.backbone.parameters():
        if id(param) in fc_param_ids:
            assert param.requires_grad is True
        else:
            assert param.requires_grad is False

    model.set_backbone_trainable(True)
    assert all(param.requires_grad for param in model.backbone.parameters())


def test_spectrogram_resnet18_fit_model_smoke_cpu(tmp_path: Path) -> None:
    set_seed(42)
    rng = np.random.default_rng(42)
    records = [(rng.normal(size=1024).astype(np.float32), i % 4) for i in range(8)]
    train_ds = CachedEcgDataset(records[:6], window_samples=512, mode="train", seed=42)
    val_ds = CachedEcgDataset(records[6:], window_samples=512, mode="eval")
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

    device = torch.device("cpu")
    model = SpectrogramResNet18(
        num_classes=4,
        pretrained=False,
        freeze_backbone=True,
        dropout=0.2,
        image_size=(64, 64),
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    ckpt_path = tmp_path / "spec_resnet18_best.pt"
    history = fit_model(
        model,
        train_loader,
        val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=2,
        patience=5,
        checkpoint_path=ckpt_path,
    )

    assert ckpt_path.is_file()
    assert len(history["train_loss"]) == 2
    assert len(history["val_acc"]) == 2
    assert len(history["val_macro_f1"]) == 2
