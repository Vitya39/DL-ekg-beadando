"""Egységtesztek a 4. fázis 1D ResNet + BiGRU modelljéhez és tanítási kiegészítéseihez."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from ecg_project.models.resnet_bigru import ResidualBlock1D, ResNetBiGRU
from ecg_project.training.plots import plot_accuracy_per_epoch
from ecg_project.training.trainer import CachedEcgDataset, fit_model, set_seed


def test_residual_block_same_channel_and_downsampling_shapes() -> None:
    same_block = ResidualBlock1D(32, 32, kernel_size=7, stride=1, dropout=0.1)
    assert isinstance(same_block.shortcut, nn.Identity)
    x = torch.randn(4, 32, 128, dtype=torch.float32)
    y_same = same_block(x)
    assert y_same.shape == (4, 32, 128)
    assert torch.isfinite(y_same).all()

    down_block = ResidualBlock1D(32, 64, kernel_size=7, stride=2, dropout=0.1)
    assert isinstance(down_block.shortcut, nn.Sequential)
    y_down = down_block(x)
    assert y_down.shape == (4, 64, 64)
    assert torch.isfinite(y_down).all()


def test_resnet_bigru_forward_shapes_and_variable_length() -> None:
    model = ResNetBiGRU(num_classes=4, gru_hidden=128, gru_layers=2, dropout=0.3)

    x_std = torch.randn(4, 1, 2700, dtype=torch.float32)
    logits_std = model(x_std)
    assert logits_std.shape == (4, 4)
    assert logits_std.dtype == torch.float32
    assert torch.isfinite(logits_std).all()

    x_var = torch.randn(2, 1, 1500, dtype=torch.float32)
    logits_var = model(x_var)
    assert logits_var.shape == (2, 4)
    assert logits_var.dtype == torch.float32
    assert torch.isfinite(logits_var).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_classes": 0},
        {"gru_hidden": 0},
        {"gru_layers": 0},
        {"dropout": -0.1},
        {"dropout": 1.0},
    ],
)
def test_resnet_bigru_invalid_args_raise(kwargs: dict[str, int | float]) -> None:
    with pytest.raises(ValueError):
        ResNetBiGRU(**kwargs)


def test_resnet_bigru_backward_gradient_flow() -> None:
    set_seed(42)
    model = ResNetBiGRU(num_classes=4, gru_hidden=32, gru_layers=2, dropout=0.2)
    x = torch.randn(4, 1, 600, dtype=torch.float32)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.int64)

    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, targets)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Hiányzó gradiens: {name}"
            assert torch.isfinite(param.grad).all(), f"Nem véges gradiens: {name}"


def test_resnet_bigru_fit_model_smoke_with_grad_clip_and_custom_title(tmp_path: Path) -> None:
    set_seed(42)
    rng = np.random.default_rng(42)
    records = [(rng.normal(size=1024).astype(np.float32), i % 4) for i in range(16)]
    train_ds = CachedEcgDataset(records[:12], window_samples=512, mode="train", seed=42)
    val_ds = CachedEcgDataset(records[12:], window_samples=512, mode="eval")
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

    device = torch.device("cpu")
    model = ResNetBiGRU(num_classes=4, gru_hidden=32, gru_layers=2, dropout=0.2).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    ckpt_path = tmp_path / "resnet_bigru_best.pt"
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
        grad_clip_norm=1.0,
    )

    assert ckpt_path.is_file()
    assert len(history["train_loss"]) == 2
    assert len(history["val_acc"]) == 2
    assert len(history["val_macro_f1"]) == 2

    plot_path = plot_accuracy_per_epoch(
        history,
        tmp_path / "resnet_bigru_acc.png",
        target_accuracy=0.80,
        title="Pontosság alakulása epochonként (1D ResNet + BiGRU)",
    )
    assert plot_path.is_file() and plot_path.stat().st_size > 0
