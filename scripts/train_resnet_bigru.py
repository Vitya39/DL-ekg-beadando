"""CLI script az 1D ResNet + BiGRU hibrid modell tanításához és validációs kiértékeléséhez."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from ecg_project.evaluation.metrics import format_metrics_report
from ecg_project.models.resnet_bigru import ResNetBiGRU
from ecg_project.preprocessing.augment import EcgAugmenter
from ecg_project.training.plots import plot_accuracy_per_epoch, plot_learning_curves
from ecg_project.training.trainer import (
    CachedEcgDataset,
    compute_class_weights,
    evaluate_loader,
    evaluate_sliding_windows,
    fit_model,
    preload_split,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESS_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
TRAIN_CONFIG_PATH = PROJECT_ROOT / "configs" / "train_resnet_bigru.yaml"
SPLITS_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "splits.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training2017"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "resnet_bigru_best.pt"
METRICS_PATH = PROJECT_ROOT / "reports" / "resnet_bigru_val_metrics.json"
ACCURACY_PLOT_PATH = PROJECT_ROOT / "reports" / "figures" / "resnet_bigru_accuracy_per_epoch.png"
CURVES_PLOT_PATH = PROJECT_ROOT / "reports" / "figures" / "resnet_bigru_learning_curves.png"


def main() -> None:
    """Betölti a konfigokat, betanítja az 1D ResNet + BiGRU modellt, majd kiértékeli a `val` halmazon."""
    with PREPROCESS_CONFIG_PATH.open("r", encoding="utf-8") as f:
        preprocess_cfg = yaml.safe_load(f)
    with TRAIN_CONFIG_PATH.open("r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    seed = int(train_cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eszköz: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    splits_df = pd.read_csv(SPLITS_CSV_PATH)
    target_fs = float(preprocess_cfg["signal"]["target_fs"])
    window_samples = round(float(preprocess_cfg["windowing"]["window_sec"]) * target_fs)
    stride_samples = round(float(preprocess_cfg["windowing"]["eval_stride_sec"]) * target_fs)

    train_records = preload_split(splits_df, RAW_DIR, "train", preprocess_cfg)
    val_records = preload_split(splits_df, RAW_DIR, "val", preprocess_cfg)

    aug_cfg = preprocess_cfg["augmentation"]
    augmenter = EcgAugmenter(
        invert_prob=float(aug_cfg["invert_prob"]),
        noise_std=float(aug_cfg["noise_std"]),
        scale_range=(float(aug_cfg["scale_range"][0]), float(aug_cfg["scale_range"][1])),
        rng=np.random.default_rng(seed),
    )

    train_ds = CachedEcgDataset(
        train_records,
        window_samples=window_samples,
        mode="train",
        augmenter=augmenter,
        seed=seed,
    )
    val_ds = CachedEcgDataset(val_records, window_samples=window_samples, mode="eval")

    batch_size = int(train_cfg["batch_size"])
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_memory)

    num_classes = int(train_cfg["num_classes"])
    model = ResNetBiGRU(
        num_classes=num_classes,
        gru_hidden=int(train_cfg["gru_hidden"]),
        gru_layers=int(train_cfg["gru_layers"]),
        dropout=float(train_cfg["dropout"]),
    ).to(device)

    weight: torch.Tensor | None = None
    if bool(train_cfg["use_class_weights"]):
        train_labels = [label_idx for _, label_idx in train_records]
        weight = compute_class_weights(train_labels, num_classes=num_classes).to(device)
        print(f"Osztálysúlyok: {[round(w, 3) for w in weight.cpu().tolist()]}")

    criterion = nn.CrossEntropyLoss(
        weight=weight,
        label_smoothing=float(train_cfg.get("label_smoothing", 0.0)),
    )
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(train_cfg["lr_scheduler_factor"]),
        patience=int(train_cfg["lr_scheduler_patience"]),
    )

    grad_clip_raw = train_cfg.get("grad_clip_norm")
    grad_clip_norm = float(grad_clip_raw) if grad_clip_raw is not None else None

    history = fit_model(
        model,
        train_loader,
        val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=int(train_cfg["epochs"]),
        patience=int(train_cfg["early_stopping_patience"]),
        checkpoint_path=CHECKPOINT_PATH,
        grad_clip_norm=grad_clip_norm,
    )

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    val_center = evaluate_loader(model, val_loader, criterion, device)
    val_sliding = evaluate_sliding_windows(
        model,
        val_records,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
    )

    print("\n--- Validációs kiértékelés (középső ablak) ---")
    print(format_metrics_report(val_center))
    print("\n--- Validációs kiértékelés (csúszó ablakok átlaga) ---")
    print(format_metrics_report(val_sliding))

    best_epoch = int(np.argmax(history["val_macro_f1"])) + 1
    report = {
        "device": str(device),
        "best_epoch": best_epoch,
        "config": train_cfg,
        "val_center": val_center,
        "val_sliding": val_sliding,
        "history": history,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    plot_accuracy_per_epoch(
        history,
        ACCURACY_PLOT_PATH,
        target_accuracy=float(train_cfg["target_accuracy"]),
        title="Pontosság alakulása epochonként (1D ResNet + BiGRU)",
    )
    plot_learning_curves(history, CURVES_PLOT_PATH)

    print(f"\nCheckpoint: {CHECKPOINT_PATH}")
    print(f"Metrikák:   {METRICS_PATH}")
    print(f"Ábrák:      {ACCURACY_PLOT_PATH}, {CURVES_PLOT_PATH}")


if __name__ == "__main__":
    main()
