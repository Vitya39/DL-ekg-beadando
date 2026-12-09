"""PyTorch tanítási segédfüggvények, RAM-cache dataset és kiértékelés."""

import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ecg_project.data.physionet import LABEL_TO_IDX, load_physionet_record
from ecg_project.evaluation.metrics import compute_classification_metrics
from ecg_project.preprocessing.augment import EcgAugmenter
from ecg_project.preprocessing.signal import (
    extract_sliding_windows,
    extract_window,
    preprocess_signal,
)


def set_seed(seed: int) -> None:
    """Rögzíti a Python, NumPy és PyTorch (CPU + CUDA) véletlenszám-generátorokat."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels: list[int], num_classes: int = 4) -> torch.Tensor:
    """Gyökös csillapítású inverz gyakoriságú osztálysúlyokat számol (átlag = 1.0).

    Args:
        labels: Osztályindexek listája (`0..num_classes-1`).
        num_classes: Osztályok száma (> 0).

    Returns:
        `[num_classes]` alakú `torch.float32` súlytenzor.

    Raises:
        ValueError: Ha `labels` üres vagy `num_classes <= 0`.
    """
    if not labels:
        raise ValueError("A labels lista nem lehet üres.")
    if num_classes <= 0:
        raise ValueError("A num_classes értékének pozitívnak kell lennie.")

    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)[:num_classes]
    total = float(len(labels))
    raw = np.where(counts > 0, np.sqrt(total / (num_classes * np.maximum(counts, 1))), 0.0)
    mean_positive = float(raw[raw > 0].mean()) if np.any(raw > 0) else 1.0
    normalized = raw / mean_positive
    return torch.tensor(normalized, dtype=torch.float32)


class CachedEcgDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """RAM-ban gyorsítótárazott EKG Dataset gyors GPU-s tanításhoz."""

    def __init__(
        self,
        records: list[tuple[np.ndarray, int]],
        window_samples: int = 2700,
        mode: Literal["train", "eval"] = "train",
        augmenter: EcgAugmenter | None = None,
        seed: int | None = None,
    ) -> None:
        if mode not in ("train", "eval"):
            raise ValueError(f"Érvénytelen mode: {mode!r}. Várt: 'train' vagy 'eval'.")
        if window_samples <= 0:
            raise ValueError("A window_samples értékének pozitívnak kell lennie.")

        self.records = records
        self.window_samples = window_samples
        self.mode = mode
        self.augmenter = augmenter if mode == "train" else None
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal, label_idx = self.records[index]
        if self.mode == "train":
            window = extract_window(signal, self.window_samples, mode="random", rng=self.rng)
            if self.augmenter is not None:
                window = self.augmenter(window)
        else:
            window = extract_window(signal, self.window_samples, mode="center")

        signal_tensor = torch.from_numpy(window[None, :].copy()).to(torch.float32)
        label_tensor = torch.tensor(label_idx, dtype=torch.int64)
        return signal_tensor, label_tensor


def preload_split(
    splits_df: pd.DataFrame,
    raw_dir: Path,
    split_name: str,
    preprocess_cfg: dict[str, Any],
) -> list[tuple[np.ndarray, int]]:
    """Egyszer betölti és előfeldolgozza egy felosztás összes rekordját RAM-ba.

    Args:
        splits_df: A `splits.csv` tartalma (`record_id`, `label`, `split`).
        raw_dir: A nyers WFDB fájlok mappája.
        split_name: A betöltendő felosztás neve (`"train"` vagy `"val"`).
        preprocess_cfg: A `configs/preprocessing.yaml` tartalma.

    Returns:
        `(előfeldolgozott_1d_jel, osztályindex)` párok listája.
    """
    subset = splits_df.loc[splits_df["split"] == split_name, ["record_id", "label"]]
    if subset.empty:
        raise ValueError(f"A(z) {split_name!r} felosztás üres.")

    sig_cfg = preprocess_cfg["signal"]
    raw_path = Path(raw_dir)
    records: list[tuple[np.ndarray, int]] = []
    rows = list(zip(subset["record_id"].astype(str), subset["label"].astype(str), strict=True))

    for record_id, label in tqdm(rows, desc=f"Betöltés ({split_name})", unit="rekord"):
        signal, fs = load_physionet_record(raw_path / record_id)
        processed = preprocess_signal(
            signal,
            orig_fs=fs,
            target_fs=float(sig_cfg["target_fs"]),
            lowcut=float(sig_cfg["bandpass_low_hz"]),
            highcut=float(sig_cfg["bandpass_high_hz"]),
            filter_order=int(sig_cfg["filter_order"]),
            norm_method=sig_cfg["norm_method"],
            norm_eps=float(sig_cfg["norm_eps"]),
            clip_value=float(sig_cfg["clip_value"]) if sig_cfg["clip_value"] is not None else None,
        )
        records.append((processed, LABEL_TO_IDX[label]))

    return records


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    grad_clip_norm: float | None = None,
) -> tuple[float, float]:
    """Lefuttat egy tanító epochot, visszatérve az `(átlag_loss, pontosság)` párral."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for signals, labels in loader:
        signals = signals.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(signals)
        loss = criterion(logits, labels)
        loss.backward()
        if grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += batch_size

    return total_loss / total, correct / total


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, object]:
    """Kiértékeli a modellt egy DataLoader-en (`loss` + osztályozási metrikák)."""
    model.eval()
    total_loss = 0.0
    total = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for signals, labels in loader:
            signals = signals.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(signals)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total += batch_size
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    metrics = compute_classification_metrics(y_true, y_pred)
    return {"loss": total_loss / total, **metrics}


def evaluate_sliding_windows(
    model: nn.Module,
    records: list[tuple[np.ndarray, int]],
    window_samples: int,
    stride_samples: int,
    device: torch.device,
) -> dict[str, object]:
    """Felvétel-szintű kiértékelés az összes csúszó ablak softmax valószínűségének átlagolásával."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for signal, label_idx in records:
            windows = extract_sliding_windows(
                signal,
                window_samples=window_samples,
                stride_samples=stride_samples,
            )
            batch = torch.from_numpy(windows[:, None, :].copy()).to(
                device=device,
                dtype=torch.float32,
            )
            mean_probs = torch.softmax(model(batch), dim=1).mean(dim=0)
            y_true.append(label_idx)
            y_pred.append(int(mean_probs.argmax().item()))

    return compute_classification_metrics(y_true, y_pred)


def fit_model(
    model: nn.Module,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    *,
    criterion: nn.Module,
    optimizer: Optimizer,
    scheduler: ReduceLROnPlateau | None,
    device: torch.device,
    epochs: int,
    patience: int,
    checkpoint_path: Path,
    grad_clip_norm: float | None = None,
) -> dict[str, list[float]]:
    """Teljes tanítási ciklus early stoppinggal és a legjobb modell mentésével."""
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }
    best_f1 = -1.0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            grad_clip_norm=grad_clip_norm,
        )
        val_metrics = evaluate_loader(model, val_loader, criterion, device)

        val_loss = float(val_metrics["loss"])
        val_acc = float(val_metrics["accuracy"])
        val_f1 = float(val_metrics["macro_f1"])
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["lr"].append(current_lr)

        if scheduler is not None:
            scheduler.step(val_f1)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc * 100:5.1f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc * 100:5.1f}% val_f1={val_f1:.4f} | "
            f"lr={current_lr:.2e}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping a(z) {epoch}. epochnál (legjobb val Macro F1: {best_f1:.4f}).")
                break

    return history
