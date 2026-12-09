"""Kontrollált validációs kísérletek (SpecAugment, SGD vs AdamW, augmentáció abláció)."""

import json
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.optim import SGD, AdamW, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecg_project.evaluation.metrics import format_metrics_report
from ecg_project.models.resnet_bigru import ResNetBiGRU
from ecg_project.models.spectrogram_resnet import SpectrogramResNet18
from ecg_project.preprocessing.augment import EcgAugmenter
from ecg_project.training.plots import plot_accuracy_per_epoch, plot_learning_curves
from ecg_project.training.trainer import (
    CachedEcgDataset,
    evaluate_loader,
    evaluate_sliding_windows,
    fit_model,
    preload_split,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESS_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
EXPERIMENTS_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments.yaml"
SPLITS_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "splits.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training2017"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

OUTPUT_JSON_PATH = REPORTS_DIR / "val_experiments_metrics.json"
COMPARISON_PLOT_PATH = FIGURES_DIR / "val_experiments_comparison.png"


def _build_augmenter(preprocess_cfg: dict[str, Any], seed: int) -> EcgAugmenter:
    """Létrehozza az 1D EKG augmentálót a `preprocessing.yaml` beállításai alapján."""
    aug_cfg = preprocess_cfg["augmentation"]
    return EcgAugmenter(
        invert_prob=float(aug_cfg["invert_prob"]),
        noise_std=float(aug_cfg["noise_std"]),
        scale_range=(float(aug_cfg["scale_range"][0]), float(aug_cfg["scale_range"][1])),
        rng=np.random.default_rng(seed),
    )


def run_resnet18_partial_specaug(
    exp_cfg: dict[str, Any],
    train_records: list[tuple[np.ndarray, int]],
    val_records: list[tuple[np.ndarray, int]],
    preprocess_cfg: dict[str, Any],
    *,
    seed: int,
    batch_size: int,
    num_classes: int,
    target_accuracy: float,
    window_samples: int,
    stride_samples: int,
    target_fs: float,
    device: torch.device,
) -> dict[str, object]:
    """Részlegesen feloldott ResNet18 (`layer3 + layer4 + fc`) + 2D SpecAugment kísérlet."""
    print("\n=== Kísérlet 1: ResNet18 Partial Unfreeze (layer3+layer4+fc) + SpecAugment ===")
    set_seed(seed)

    augmenter = _build_augmenter(preprocess_cfg, seed)
    train_ds = CachedEcgDataset(
        train_records,
        window_samples=window_samples,
        mode="train",
        augmenter=augmenter,
        seed=seed,
    )
    val_ds = CachedEcgDataset(val_records, window_samples=window_samples, mode="eval")
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_memory)

    image_size_raw = exp_cfg.get("image_size", [128, 128])
    image_size = (int(image_size_raw[0]), int(image_size_raw[1]))
    fe_ckpt_rel = exp_cfg.get("fe_checkpoint")
    fe_ckpt_path = PROJECT_ROOT / str(fe_ckpt_rel) if fe_ckpt_rel else None
    warm_started = fe_ckpt_path is not None and fe_ckpt_path.is_file()

    model = SpectrogramResNet18(
        num_classes=num_classes,
        pretrained=not warm_started,
        freeze_backbone=False,
        dropout=float(exp_cfg["dropout"]),
        fs=target_fs,
        image_size=image_size,
        spec_augment=bool(exp_cfg["spec_augment"]),
    ).to(device)

    if warm_started and fe_ckpt_path is not None:
        model.load_state_dict(torch.load(fe_ckpt_path, map_location=device, weights_only=True))
        print(f"Warm-start a meglévő FE checkpointból: {fe_ckpt_path}")
    else:
        print("FE checkpoint nem található, ImageNet előtanított súlyokról indulunk.")

    unfreeze_names = [str(name) for name in exp_cfg["unfreeze_layers"]]
    model.unfreeze_layers(unfreeze_names)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Tanítható paraméterek ({'+'.join(unfreeze_names)}+fc): {trainable_params:,} / {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=float(exp_cfg.get("label_smoothing", 0.0)))
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(exp_cfg["learning_rate"]),
        weight_decay=float(exp_cfg["weight_decay"]),
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(exp_cfg.get("lr_scheduler_factor", 0.5)),
        patience=int(exp_cfg.get("lr_scheduler_patience", 2)),
    )

    ckpt_path = CHECKPOINTS_DIR / "spectrogram_resnet18_partial_specaug_best.pt"
    history = fit_model(
        model,
        train_loader,
        val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=int(exp_cfg["epochs"]),
        patience=int(exp_cfg["patience"]),
        checkpoint_path=ckpt_path,
    )

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_center = evaluate_loader(model, val_loader, criterion, device)
    val_sliding = evaluate_sliding_windows(
        model,
        val_records,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
    )

    print("\n--- ResNet18 Partial + SpecAug (középső ablak) ---")
    print(format_metrics_report(val_center))
    print("\n--- ResNet18 Partial + SpecAug (csúszó ablakok átlaga) ---")
    print(format_metrics_report(val_sliding))

    plot_accuracy_per_epoch(
        history,
        FIGURES_DIR / "exp_resnet18_partial_specaug_accuracy.png",
        target_accuracy=target_accuracy,
        title="Pontosság alakulása (ResNet18 – Partial Unfreeze + SpecAugment)",
    )
    plot_learning_curves(history, FIGURES_DIR / "exp_resnet18_partial_specaug_curves.png")

    return {
        "checkpoint": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        "warm_started_from_fe": warm_started,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "best_epoch": int(np.argmax(history["val_macro_f1"])) + 1,
        "val_center": val_center,
        "val_sliding": val_sliding,
        "history": history,
    }


def run_resnet_bigru_variant(
    name: str,
    exp_cfg: dict[str, Any],
    train_records: list[tuple[np.ndarray, int]],
    val_records: list[tuple[np.ndarray, int]],
    preprocess_cfg: dict[str, Any],
    *,
    seed: int,
    batch_size: int,
    num_classes: int,
    target_accuracy: float,
    window_samples: int,
    stride_samples: int,
    device: torch.device,
    optimizer_type: Literal["adamw", "sgd"] = "adamw",
    use_augmentation: bool = True,
) -> dict[str, object]:
    """ResNet+BiGRU kontrollált variáns tanítása (optimalizáló vagy augmentáció abláció)."""
    print(
        f"\n=== Kísérlet: {name} "
        f"(optimizer={optimizer_type}, augmentation={use_augmentation}) ==="
    )
    set_seed(seed)

    augmenter = _build_augmenter(preprocess_cfg, seed) if use_augmentation else None
    train_ds = CachedEcgDataset(
        train_records,
        window_samples=window_samples,
        mode="train",
        augmenter=augmenter,
        seed=seed,
    )
    val_ds = CachedEcgDataset(val_records, window_samples=window_samples, mode="eval")
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_memory)

    model = ResNetBiGRU(
        num_classes=num_classes,
        gru_hidden=int(exp_cfg["gru_hidden"]),
        gru_layers=int(exp_cfg["gru_layers"]),
        dropout=float(exp_cfg["dropout"]),
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(exp_cfg.get("label_smoothing", 0.0)))
    optimizer: Optimizer
    if optimizer_type == "sgd":
        optimizer = SGD(
            model.parameters(),
            lr=float(exp_cfg["learning_rate"]),
            momentum=float(exp_cfg.get("momentum", 0.9)),
            weight_decay=float(exp_cfg["weight_decay"]),
        )
    elif optimizer_type == "adamw":
        optimizer = AdamW(
            model.parameters(),
            lr=float(exp_cfg["learning_rate"]),
            weight_decay=float(exp_cfg["weight_decay"]),
        )
    else:
        raise ValueError(f"Ismeretlen optimizer_type: {optimizer_type!r}. Várt: 'adamw' vagy 'sgd'.")

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(exp_cfg.get("lr_scheduler_factor", 0.5)),
        patience=int(exp_cfg.get("lr_scheduler_patience", 3)),
    )
    grad_clip_raw = exp_cfg.get("grad_clip_norm")
    grad_clip_norm = float(grad_clip_raw) if grad_clip_raw is not None else None

    ckpt_path = CHECKPOINTS_DIR / f"{name}_best.pt"
    history = fit_model(
        model,
        train_loader,
        val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=int(exp_cfg["epochs"]),
        patience=int(exp_cfg["patience"]),
        checkpoint_path=ckpt_path,
        grad_clip_norm=grad_clip_norm,
    )

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_center = evaluate_loader(model, val_loader, criterion, device)
    val_sliding = evaluate_sliding_windows(
        model,
        val_records,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
    )

    print(f"\n--- {name} validáció (középső ablak) ---")
    print(format_metrics_report(val_center))
    print(f"\n--- {name} validáció (csúszó ablakok átlaga) ---")
    print(format_metrics_report(val_sliding))

    plot_accuracy_per_epoch(
        history,
        FIGURES_DIR / f"exp_{name}_accuracy.png",
        target_accuracy=target_accuracy,
        title=f"Pontosság alakulása ({name})",
    )

    return {
        "checkpoint": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        "optimizer": optimizer_type,
        "use_augmentation": use_augmentation,
        "best_epoch": int(np.argmax(history["val_macro_f1"])) + 1,
        "val_center": val_center,
        "val_sliding": val_sliding,
        "history": history,
    }


def load_previous_val_summary(reports_dir: Path) -> list[dict[str, object]]:
    """Összegyűjti a korábbi modellek validációs metrikáit a JSON jelentésekből."""
    rows: list[dict[str, object]] = []

    baseline_path = reports_dir / "baseline_val_metrics.json"
    if baseline_path.is_file():
        with baseline_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        rows.append(
            {
                "name": "Baseline (RandomForest)",
                "val_accuracy": float(data["accuracy"]),
                "val_macro_f1": float(data["macro_f1"]),
            }
        )

    cnn_path = reports_dir / "cnn1d_val_metrics.json"
    if cnn_path.is_file():
        with cnn_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        sliding = data["val_sliding"]
        rows.append(
            {
                "name": "1D CNN",
                "val_accuracy": float(sliding["accuracy"]),
                "val_macro_f1": float(sliding["macro_f1"]),
            }
        )

    resnet_path = reports_dir / "spectrogram_resnet18_val_metrics.json"
    if resnet_path.is_file():
        with resnet_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        fe_sliding = data["feature_extraction"]["val_sliding"]
        ft_sliding = data["fine_tuning"]["val_sliding"]
        rows.append(
            {
                "name": "ResNet18 FE",
                "val_accuracy": float(fe_sliding["accuracy"]),
                "val_macro_f1": float(fe_sliding["macro_f1"]),
            }
        )
        rows.append(
            {
                "name": "ResNet18 Full FT",
                "val_accuracy": float(ft_sliding["accuracy"]),
                "val_macro_f1": float(ft_sliding["macro_f1"]),
            }
        )

    bigru_path = reports_dir / "resnet_bigru_val_metrics.json"
    if bigru_path.is_file():
        with bigru_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        sliding = data["val_sliding"]
        rows.append(
            {
                "name": "ResNet+BiGRU (AdamW + Aug)",
                "val_accuracy": float(sliding["accuracy"]),
                "val_macro_f1": float(sliding["macro_f1"]),
            }
        )

    return rows


def plot_val_experiment_summary(
    summary_rows: list[dict[str, object]],
    output_path: Path,
    target_accuracy: float = 0.80,
) -> Path:
    """Vízszintes csoportosított oszlopdiagram az összes validációs futásról.

    Args:
        summary_rows: Dict lista `name`, `val_accuracy` (0..1) és `val_macro_f1` (0..1) kulcsokkal.
        output_path: Mentendő PNG fájl útvonala.
        target_accuracy: Célpontosság függőleges vonala 0..1 skálán (alapértelmezett: 0.80).

    Returns:
        A lementett PNG fájl útvonala (`Path`).

    Raises:
        ValueError: Ha `summary_rows` üres.
    """
    if not summary_rows:
        raise ValueError("A summary_rows lista nem lehet üres.")

    names = [str(row["name"]) for row in summary_rows]
    acc_pct = [float(row["val_accuracy"]) * 100.0 for row in summary_rows]
    f1_pct = [float(row["val_macro_f1"]) * 100.0 for row in summary_rows]
    target_pct = target_accuracy * 100.0

    y = np.arange(len(names), dtype=np.float64)
    bar_h = 0.36
    fig_height = max(5.6, len(names) * 0.72 + 1.6)
    fig, ax = plt.subplots(figsize=(11.5, fig_height))

    bars_acc = ax.barh(
        y - bar_h / 2,
        acc_pct,
        height=bar_h,
        color="#4c78a8",
        label="Val Accuracy (%)",
        zorder=2,
    )
    bars_f1 = ax.barh(
        y + bar_h / 2,
        f1_pct,
        height=bar_h,
        color="#f58518",
        label="Val Macro F1 (%)",
        zorder=2,
    )
    ax.axvline(
        target_pct,
        color="#d62728",
        linestyle="--",
        linewidth=2.0,
        label=f"{target_pct:.0f}% célpontosság",
        zorder=3,
    )

    label_bbox = {"facecolor": "white", "alpha": 0.9, "edgecolor": "none", "pad": 1.2}
    for bar, value in zip(bars_acc, acc_pct, strict=True):
        ax.text(
            value + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#2b4c70",
            bbox=label_bbox,
            zorder=5,
        )
    for bar, value in zip(bars_f1, f1_pct, strict=True):
        ax.text(
            value + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#a35200",
            bbox=label_bbox,
            zorder=5,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 105.0)
    ax.set_xlabel("Érték (%)", fontsize=11)
    ax.set_title(
        "Validációs kísérletek összehasonlítása (csúszó ablakos val)",
        fontsize=13,
        pad=38,
    )
    ax.grid(True, axis="x", linestyle=":", alpha=0.5, zorder=1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    """Egyszer betölti a `train` és `val` halmazt, majd lefuttatja a 3 kontrollált kísérletet."""
    with PREPROCESS_CONFIG_PATH.open("r", encoding="utf-8") as f:
        preprocess_cfg = yaml.safe_load(f)
    with EXPERIMENTS_CONFIG_PATH.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    seed = int(exp_cfg["seed"])
    batch_size = int(exp_cfg["batch_size"])
    num_classes = int(exp_cfg["num_classes"])
    target_accuracy = float(exp_cfg["target_accuracy"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eszköz: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    splits_df = pd.read_csv(SPLITS_CSV_PATH)
    target_fs = float(preprocess_cfg["signal"]["target_fs"])
    window_samples = round(float(preprocess_cfg["windowing"]["window_sec"]) * target_fs)
    stride_samples = round(float(preprocess_cfg["windowing"]["eval_stride_sec"]) * target_fs)

    # Szigorúan csak train és val felosztás! A test halmazhoz itt NEM nyúlunk!
    train_records = preload_split(splits_df, RAW_DIR, "train", preprocess_cfg)
    val_records = preload_split(splits_df, RAW_DIR, "val", preprocess_cfg)

    res_resnet_partial = run_resnet18_partial_specaug(
        exp_cfg["resnet18_partial_specaug"],
        train_records,
        val_records,
        preprocess_cfg,
        seed=seed,
        batch_size=batch_size,
        num_classes=num_classes,
        target_accuracy=target_accuracy,
        window_samples=window_samples,
        stride_samples=stride_samples,
        target_fs=target_fs,
        device=device,
    )
    res_bigru_sgd = run_resnet_bigru_variant(
        "resnet_bigru_sgd",
        exp_cfg["resnet_bigru_sgd"],
        train_records,
        val_records,
        preprocess_cfg,
        seed=seed,
        batch_size=batch_size,
        num_classes=num_classes,
        target_accuracy=target_accuracy,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
        optimizer_type="sgd",
        use_augmentation=bool(exp_cfg["resnet_bigru_sgd"]["use_augmentation"]),
    )
    res_bigru_no_aug = run_resnet_bigru_variant(
        "resnet_bigru_no_aug",
        exp_cfg["resnet_bigru_no_aug"],
        train_records,
        val_records,
        preprocess_cfg,
        seed=seed,
        batch_size=batch_size,
        num_classes=num_classes,
        target_accuracy=target_accuracy,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
        optimizer_type="adamw",
        use_augmentation=bool(exp_cfg["resnet_bigru_no_aug"]["use_augmentation"]),
    )

    experiments = {
        "resnet18_partial_specaug": res_resnet_partial,
        "resnet_bigru_sgd": res_bigru_sgd,
        "resnet_bigru_no_aug": res_bigru_no_aug,
    }

    summary_rows = load_previous_val_summary(REPORTS_DIR)
    new_rows: list[tuple[str, dict[str, object]]] = [
        ("ResNet18 Partial + SpecAug", res_resnet_partial),
        ("ResNet+BiGRU (SGD + Aug)", res_bigru_sgd),
        ("ResNet+BiGRU (AdamW, no aug)", res_bigru_no_aug),
    ]
    for label, result in new_rows:
        sliding = result["val_sliding"]
        assert isinstance(sliding, dict)
        summary_rows.append(
            {
                "name": label,
                "val_accuracy": float(sliding["accuracy"]),
                "val_macro_f1": float(sliding["macro_f1"]),
            }
        )

    report = {
        "device": str(device),
        "config": exp_cfg,
        "experiments": experiments,
        "comparison_summary": summary_rows,
    }
    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    plot_val_experiment_summary(summary_rows, COMPARISON_PLOT_PATH, target_accuracy=target_accuracy)

    print("\n=== Validációs kísérletek összehasonlítása (csúszó ablakos val) ===")
    print(f"{'Modell / Kísérlet':<42} | {'Val Acc':>8} | {'Val Macro F1':>12}")
    print("-" * 68)
    for row in summary_rows:
        acc_val = float(row["val_accuracy"]) * 100.0
        f1_val = float(row["val_macro_f1"])
        print(f"{row['name']!s:<42} | {acc_val:7.2f}% | {f1_val:12.4f}")

    print(f"\nMentve: {OUTPUT_JSON_PATH}")
    print(f"Ábra:   {COMPARISON_PLOT_PATH}")


if __name__ == "__main__":
    main()
