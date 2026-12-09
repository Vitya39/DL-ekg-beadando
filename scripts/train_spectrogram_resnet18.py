"""CLI script a 2D spektrogram + ImageNet ResNet18 kétlépcsős transfer learning tanításához."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecg_project.data.physionet import LABEL_TO_IDX
from ecg_project.evaluation.metrics import CLASS_LABELS, format_metrics_report
from ecg_project.models.spectrogram_resnet import SpectrogramResNet18, signal_to_spectrogram
from ecg_project.preprocessing.augment import EcgAugmenter
from ecg_project.preprocessing.signal import extract_window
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
TRAIN_CONFIG_PATH = PROJECT_ROOT / "configs" / "train_spectrogram_resnet18.yaml"
SPLITS_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "splits.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training2017"

FE_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "spectrogram_resnet18_fe_best.pt"
FT_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "spectrogram_resnet18_ft_best.pt"
METRICS_PATH = PROJECT_ROOT / "reports" / "spectrogram_resnet18_val_metrics.json"
EXAMPLES_PLOT_PATH = PROJECT_ROOT / "reports" / "figures" / "spectrogram_examples.png"
FE_ACCURACY_PLOT_PATH = (
    PROJECT_ROOT / "reports" / "figures" / "spectrogram_resnet18_fe_accuracy_per_epoch.png"
)
FT_ACCURACY_PLOT_PATH = (
    PROJECT_ROOT / "reports" / "figures" / "spectrogram_resnet18_accuracy_per_epoch.png"
)
FT_CURVES_PLOT_PATH = (
    PROJECT_ROOT / "reports" / "figures" / "spectrogram_resnet18_learning_curves.png"
)

CLASS_TITLES: dict[str, str] = {
    "N": "N – Normál szinuszritmus",
    "O": "O – Egyéb ritmus",
    "A": "A – Pitvarfibrilláció",
    "~": "~ – Zajos felvétel",
}


def save_example_spectrograms(
    val_records: list[tuple[np.ndarray, int]],
    output_path: Path,
    fs: float = 300.0,
    window_samples: int = 2700,
) -> Path:
    """2x2 ábrán elment egy-egy 9 másodperces 2D spektrogram példát mind a 4 EKG osztályból.

    Args:
        val_records: Validációs `(előfeldolgozott_jel, osztályindex)` párok listája.
        output_path: A mentendő PNG fájl útvonala.
        fs: Mintavételezési frekvencia Hz-ben.
        window_samples: Kivágott középső ablak hossza mintákban.

    Returns:
        A lementett PNG ábra útvonala (`Path`).
    """
    examples: dict[str, np.ndarray] = {}
    for label in CLASS_LABELS:
        target_idx = LABEL_TO_IDX[label]
        for signal, label_idx in val_records:
            if label_idx == target_idx:
                examples[label] = signal
                break

    duration_sec = window_samples / fs
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))

    with torch.no_grad():
        for ax, label in zip(axes.flat, CLASS_LABELS, strict=True):
            signal = examples.get(label)
            ax.set_title(CLASS_TITLES[label], fontsize=11)
            ax.set_xlabel("Idő (mp)")
            ax.set_ylabel("Frekvencia (Hz)")
            if signal is None:
                ax.text(0.5, 0.5, "Nincs minta", ha="center", va="center", transform=ax.transAxes)
                continue

            window = extract_window(signal, window_samples, mode="center")
            tensor = torch.from_numpy(window[None, None, :].copy()).to(torch.float32)
            spec = signal_to_spectrogram(tensor, fs=fs)[0, 0].cpu().numpy()
            ax.imshow(
                spec,
                origin="lower",
                aspect="auto",
                cmap="magma",
                extent=(0.0, duration_sec, 0.0, 45.0),
            )

    fig.suptitle(f"Példa 2D spektrogramok osztályonként ({duration_sec:.0f} mp, 0–45 Hz)", fontsize=13)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    """Kétlépcsős (Feature Extraction -> Fine-Tuning) ResNet18 tanítás és `val` kiértékelés."""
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

    # Csak a train és val felosztást töltjük be; a test halmazhoz szigorúan nem nyúlunk!
    train_records = preload_split(splits_df, RAW_DIR, "train", preprocess_cfg)
    val_records = preload_split(splits_df, RAW_DIR, "val", preprocess_cfg)

    save_example_spectrograms(
        val_records,
        EXAMPLES_PLOT_PATH,
        fs=target_fs,
        window_samples=window_samples,
    )
    print(f"Példa spektrogramok mentve: {EXAMPLES_PLOT_PATH}")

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
    image_size = (int(train_cfg["image_size"][0]), int(train_cfg["image_size"][1]))
    weight_decay = float(train_cfg["weight_decay"])
    target_accuracy = float(train_cfg["target_accuracy"])

    weight: torch.Tensor | None = None
    if bool(train_cfg["use_class_weights"]):
        train_labels = [label_idx for _, label_idx in train_records]
        weight = compute_class_weights(train_labels, num_classes=num_classes).to(device)
        print(f"Osztálysúlyok: {[round(w, 3) for w in weight.cpu().tolist()]}")

    criterion = nn.CrossEntropyLoss(
        weight=weight,
        label_smoothing=float(train_cfg.get("label_smoothing", 0.0)),
    )

    model = SpectrogramResNet18(
        num_classes=num_classes,
        pretrained=bool(train_cfg["pretrained"]),
        freeze_backbone=True,
        dropout=float(train_cfg["dropout"]),
        fs=target_fs,
        image_size=image_size,
    ).to(device)

    # 1. szakasz – Feature Extraction (befagyasztott ResNet18 gerinc, csak az fc fej tanul)
    fe_cfg = train_cfg["feature_extraction"]
    print("\n=== 1. szakasz: Feature Extraction (befagyasztott ResNet18) ===")
    fe_optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(fe_cfg["learning_rate"]),
        weight_decay=weight_decay,
    )
    fe_scheduler = ReduceLROnPlateau(
        fe_optimizer,
        mode="max",
        factor=float(fe_cfg["lr_scheduler_factor"]),
        patience=int(fe_cfg["lr_scheduler_patience"]),
    )
    fe_history = fit_model(
        model,
        train_loader,
        val_loader,
        criterion=criterion,
        optimizer=fe_optimizer,
        scheduler=fe_scheduler,
        device=device,
        epochs=int(fe_cfg["epochs"]),
        patience=int(fe_cfg["patience"]),
        checkpoint_path=FE_CHECKPOINT_PATH,
    )

    model.load_state_dict(torch.load(FE_CHECKPOINT_PATH, map_location=device, weights_only=True))
    fe_val_center = evaluate_loader(model, val_loader, criterion, device)
    fe_val_sliding = evaluate_sliding_windows(
        model,
        val_records,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
    )

    print("\n--- Feature Extraction validáció (középső ablak) ---")
    print(format_metrics_report(fe_val_center))
    print("\n--- Feature Extraction validáció (csúszó ablakok átlaga) ---")
    print(format_metrics_report(fe_val_sliding))

    plot_accuracy_per_epoch(
        fe_history,
        FE_ACCURACY_PLOT_PATH,
        target_accuracy=target_accuracy,
        title="Pontosság alakulása epochonként (ResNet18 – Feature Extraction)",
    )

    # 2. szakasz – Fine-Tuning (teljes ResNet18 gerinc feloldása kisebb tanulási rátával)
    ft_cfg = train_cfg["fine_tuning"]
    print("\n=== 2. szakasz: Fine-Tuning (teljes ResNet18 finomhangolás) ===")
    model.set_backbone_trainable(True)
    ft_optimizer = AdamW(
        model.parameters(),
        lr=float(ft_cfg["learning_rate"]),
        weight_decay=weight_decay,
    )
    ft_scheduler = ReduceLROnPlateau(
        ft_optimizer,
        mode="max",
        factor=float(ft_cfg["lr_scheduler_factor"]),
        patience=int(ft_cfg["lr_scheduler_patience"]),
    )
    ft_history = fit_model(
        model,
        train_loader,
        val_loader,
        criterion=criterion,
        optimizer=ft_optimizer,
        scheduler=ft_scheduler,
        device=device,
        epochs=int(ft_cfg["epochs"]),
        patience=int(ft_cfg["patience"]),
        checkpoint_path=FT_CHECKPOINT_PATH,
    )

    model.load_state_dict(torch.load(FT_CHECKPOINT_PATH, map_location=device, weights_only=True))
    ft_val_center = evaluate_loader(model, val_loader, criterion, device)
    ft_val_sliding = evaluate_sliding_windows(
        model,
        val_records,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
    )

    print("\n--- Fine-Tuning validáció (középső ablak) ---")
    print(format_metrics_report(ft_val_center))
    print("\n--- Fine-Tuning validáció (csúszó ablakok átlaga) ---")
    print(format_metrics_report(ft_val_sliding))

    plot_accuracy_per_epoch(
        ft_history,
        FT_ACCURACY_PLOT_PATH,
        target_accuracy=target_accuracy,
        title="Pontosság alakulása epochonként (ResNet18 – Fine-Tuning)",
    )
    plot_learning_curves(ft_history, FT_CURVES_PLOT_PATH)

    report = {
        "device": str(device),
        "config": train_cfg,
        "feature_extraction": {
            "best_epoch": int(np.argmax(fe_history["val_macro_f1"])) + 1,
            "val_center": fe_val_center,
            "val_sliding": fe_val_sliding,
            "history": fe_history,
        },
        "fine_tuning": {
            "best_epoch": int(np.argmax(ft_history["val_macro_f1"])) + 1,
            "val_center": ft_val_center,
            "val_sliding": ft_val_sliding,
            "history": ft_history,
        },
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nCheckpointok: {FE_CHECKPOINT_PATH}, {FT_CHECKPOINT_PATH}")
    print(f"Metrikák:     {METRICS_PATH}")
    print(
        f"Ábrák:        {EXAMPLES_PLOT_PATH}, {FE_ACCURACY_PLOT_PATH}, "
        f"{FT_ACCURACY_PLOT_PATH}, {FT_CURVES_PLOT_PATH}"
    )


if __name__ == "__main__":
    main()
