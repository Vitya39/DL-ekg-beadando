"""Egységtesztek a 3. fázis 1D CNN modelljéhez, tanítójához és ábráihoz."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from ecg_project.models.cnn1d import SimpleEcgCNN
from ecg_project.preprocessing.augment import EcgAugmenter
from ecg_project.training.plots import plot_accuracy_per_epoch, plot_learning_curves
from ecg_project.training.trainer import (
    CachedEcgDataset,
    compute_class_weights,
    evaluate_sliding_windows,
    fit_model,
    set_seed,
    train_one_epoch,
)


def test_simple_ecg_cnn_output_shape_and_dtype() -> None:
    model = SimpleEcgCNN(num_classes=4, dropout=0.3)
    x = torch.randn(8, 1, 2700, dtype=torch.float32)

    logits = model(x)

    assert logits.shape == (8, 4)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_simple_ecg_cnn_invalid_args_raise() -> None:
    with pytest.raises(ValueError):
        SimpleEcgCNN(num_classes=0)
    with pytest.raises(ValueError):
        SimpleEcgCNN(dropout=1.0)


def test_compute_class_weights_dampened_and_normalized() -> None:
    labels = [0] * 60 + [1] * 28 + [2] * 9 + [3] * 3
    weights = compute_class_weights(labels, num_classes=4)

    assert weights.shape == (4,)
    assert weights.dtype == torch.float32
    assert weights.mean().item() == pytest.approx(1.0, abs=1e-5)
    assert weights[3] > weights[2] > weights[1] > weights[0]


def test_compute_class_weights_empty_raises() -> None:
    with pytest.raises(ValueError):
        compute_class_weights([])


def test_cached_ecg_dataset_train_and_eval_modes() -> None:
    rng = np.random.default_rng(42)
    records = [(rng.normal(size=4000).astype(np.float32), i % 4) for i in range(6)]
    augmenter = EcgAugmenter(invert_prob=1.0, noise_std=0.05, scale_range=(0.9, 1.1), rng=rng)

    train_ds = CachedEcgDataset(records, window_samples=2700, mode="train", augmenter=augmenter, seed=42)
    eval_ds = CachedEcgDataset(records, window_samples=2700, mode="eval", augmenter=augmenter)

    assert len(train_ds) == 6
    assert eval_ds.augmenter is None

    train_x, train_y = train_ds[0]
    eval_x1, eval_y1 = eval_ds[0]
    eval_x2, _ = eval_ds[0]

    assert train_x.shape == (1, 2700)
    assert train_x.dtype == torch.float32
    assert train_y.dtype == torch.int64 and train_y.ndim == 0
    assert torch.equal(eval_x1, eval_x2)
    assert eval_y1.item() == 0


def test_train_one_epoch_fit_model_and_sliding_eval_smoke(tmp_path: Path) -> None:
    set_seed(42)
    rng = np.random.default_rng(42)
    records = [(rng.normal(size=1024).astype(np.float32), i % 4) for i in range(16)]
    train_ds = CachedEcgDataset(records[:12], window_samples=512, mode="train", seed=42)
    val_ds = CachedEcgDataset(records[12:], window_samples=512, mode="eval")
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

    device = torch.device("cpu")
    model = SimpleEcgCNN(num_classes=4, dropout=0.1).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    assert np.isfinite(loss)
    assert 0.0 <= acc <= 1.0

    ckpt_path = tmp_path / "best.pt"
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

    sliding_metrics = evaluate_sliding_windows(
        model,
        records[12:],
        window_samples=512,
        stride_samples=256,
        device=device,
    )
    assert 0.0 <= float(sliding_metrics["accuracy"]) <= 1.0
    assert 0.0 <= float(sliding_metrics["macro_f1"]) <= 1.0


def test_plot_accuracy_and_learning_curves_create_pngs(tmp_path: Path) -> None:
    history = {
        "train_loss": [1.2, 0.9, 0.7],
        "val_loss": [1.1, 0.85, 0.75],
        "train_acc": [0.55, 0.72, 0.83],
        "val_acc": [0.58, 0.75, 0.82],
        "val_macro_f1": [0.45, 0.66, 0.76],
    }
    acc_path = plot_accuracy_per_epoch(history, tmp_path / "acc.png", target_accuracy=0.80)
    curves_path = plot_learning_curves(history, tmp_path / "curves.png")

    assert acc_path.is_file() and acc_path.stat().st_size > 0
    assert curves_path.is_file() and curves_path.stat().st_size > 0
