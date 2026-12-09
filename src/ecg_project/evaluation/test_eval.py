"""Végső teszthalmaz-kiértékelés: valószínűség-predikció, ROC-AUC és kiértékelő ábrák."""

from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecg_project.evaluation.metrics import CLASS_INDICES, CLASS_LABELS
from ecg_project.preprocessing.signal import extract_sliding_windows

CLASS_COLORS: tuple[str, ...] = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")


def _validate_probs_inputs(
    y_true: np.ndarray | list[int],
    y_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ellenőrzi a valódi címkék és osztályvalószínűségek alakját."""
    true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    probs_arr = np.asarray(y_probs, dtype=np.float64)
    if true_arr.size == 0:
        raise ValueError("A y_true tömb nem lehet üres.")
    expected_shape = (true_arr.shape[0], len(CLASS_LABELS))
    if probs_arr.ndim != 2 or probs_arr.shape != expected_shape:
        raise ValueError(
            f"A y_probs tömb alakjának {expected_shape}-nak kell lennie, kapott: {probs_arr.shape}."
        )
    if not np.all(np.isfinite(probs_arr)):
        raise ValueError("A y_probs tömb nem véges (NaN vagy Inf) értékeket tartalmaz.")
    return true_arr, probs_arr


def predict_sliding_windows_probs(
    model: nn.Module,
    records: list[tuple[np.ndarray, int]],
    window_samples: int,
    stride_samples: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Felvétel-szintű softmax valószínűségeket számol csúszó ablakok átlagolásával.

    Args:
        model: Kiértékelendő PyTorch modell (`[B, 1, L]` -> `[B, num_classes]`).
        records: `(előfeldolgozott_1d_jel, osztályindex)` párok listája.
        window_samples: Egy csúszó ablak hossza mintákban (> 0).
        stride_samples: A csúszó ablakok lépésköze mintákban (> 0).
        device: PyTorch futtatási eszköz (CPU vagy CUDA).

    Returns:
        `(y_true, y_probs)` pár, ahol `y_true` alakja `[N]` (`int64`),
        `y_probs` alakja `[N, 4]` (`float32`), soronként 1.0 összeggel.

    Raises:
        ValueError: Ha `records` üres, vagy az ablakparaméterek nem pozitívak.
    """
    if not records:
        raise ValueError("A records lista nem lehet üres.")
    if window_samples <= 0 or stride_samples <= 0:
        raise ValueError("A window_samples és stride_samples értékének pozitívnak kell lennie.")

    model.eval()
    y_true_list: list[int] = []
    probs_list: list[np.ndarray] = []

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
            y_true_list.append(int(label_idx))
            probs_list.append(mean_probs.cpu().numpy())

    y_true = np.asarray(y_true_list, dtype=np.int64)
    y_probs = np.vstack(probs_list).astype(np.float32)
    return y_true, y_probs


def compute_roc_auc(
    y_true: np.ndarray | list[int],
    y_probs: np.ndarray,
) -> dict[str, object]:
    """One-vs-Rest (OvR) Macro és osztályonkénti ROC-AUC metrikákat számol.

    Ha egy kis szintetikus kötegből hiányzik valamelyik osztály, az adott osztályra
    `float("nan")` értéket ad vissza kivétel dobása nélkül.

    Args:
        y_true: Valódi osztályindexek (`0="N", 1="O", 2="A", 3="~"`).
        y_probs: Prediktált osztályvalószínűségek (`[N, 4]`).

    Returns:
        Szótár `"macro_roc_auc"` (`float`) és `"per_class_roc_auc"`
        (`{"N": float, "O": float, "A": float, "~": float}`) kulcsokkal.
    """
    true_arr, probs_arr = _validate_probs_inputs(y_true, y_probs)

    per_class_roc_auc: dict[str, float] = {}
    for idx, label in zip(CLASS_INDICES, CLASS_LABELS, strict=True):
        binary_true = (true_arr == idx).astype(np.int64)
        if np.unique(binary_true).size < 2:
            per_class_roc_auc[label] = float("nan")
        else:
            per_class_roc_auc[label] = float(roc_auc_score(binary_true, probs_arr[:, idx]))

    all_classes_present = all(np.isfinite(val) for val in per_class_roc_auc.values())
    if all_classes_present:
        row_sums = probs_arr.sum(axis=1, keepdims=True)
        probs_norm = np.divide(
            probs_arr,
            row_sums,
            out=np.full_like(probs_arr, 1.0 / len(CLASS_LABELS)),
            where=row_sums > 0.0,
        )
        macro_roc_auc = float(
            roc_auc_score(
                true_arr,
                probs_norm,
                multi_class="ovr",
                average="macro",
                labels=CLASS_INDICES,
            )
        )
    else:
        valid_values = [val for val in per_class_roc_auc.values() if np.isfinite(val)]
        macro_roc_auc = float(np.mean(valid_values)) if valid_values else float("nan")

    return {
        "macro_roc_auc": macro_roc_auc,
        "per_class_roc_auc": per_class_roc_auc,
    }


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    output_path: Path,
    title: str,
) -> Path:
    """4x4-es konfúziós mátrix hőtérkép darabszámmal és sor-normalizált százalékkal.

    Args:
        cm: 4x4-es konfúziós mátrix a `["N", "O", "A", "~"]` sorrendben.
        output_path: A mentendő PNG fájl útvonala.
        title: Az ábra címe.

    Returns:
        A lementett PNG ábra útvonala (`Path`).

    Raises:
        ValueError: Ha a mátrix nem 4x4 alakú.
    """
    cm_arr = np.asarray(cm, dtype=np.int64)
    expected = (len(CLASS_LABELS), len(CLASS_LABELS))
    if cm_arr.shape != expected:
        raise ValueError(f"A konfúziós mátrixnak {expected} alakúnak kell lennie, kapott: {cm_arr.shape}.")

    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm_arr.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_arr, dtype=np.float64),
        where=row_sums > 0,
    ) * 100.0

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Sor-normalizált arány (%)", fontsize=10)

    ticks = np.arange(len(CLASS_LABELS))
    ax.set_xticks(ticks, labels=CLASS_LABELS, fontsize=11)
    ax.set_yticks(ticks, labels=CLASS_LABELS, fontsize=11)
    ax.set_xlabel("Prediktált osztály", fontsize=11)
    ax.set_ylabel("Valódi osztály", fontsize=11)
    ax.set_title(title, fontsize=12.5, pad=12)

    for i in range(len(CLASS_LABELS)):
        for j in range(len(CLASS_LABELS)):
            text_color = "white" if cm_pct[i, j] >= 50.0 else "#111111"
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10.5,
                fontweight="bold",
            )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    output_path: Path,
    title: str,
) -> Path:
    """4 osztályos One-vs-Rest ROC-görbék osztályonkénti és Macro AUC-vel.

    Args:
        y_true: Valódi osztályindexek (`[N]`).
        y_probs: Prediktált osztályvalószínűségek (`[N, 4]`).
        output_path: A mentendő PNG fájl útvonala.
        title: Az ábra címe.

    Returns:
        A lementett PNG ábra útvonala (`Path`).
    """
    true_arr, probs_arr = _validate_probs_inputs(y_true, y_probs)
    roc_metrics = compute_roc_auc(true_arr, probs_arr)
    macro_auc = float(roc_metrics["macro_roc_auc"])
    per_class = roc_metrics["per_class_roc_auc"]
    assert isinstance(per_class, dict)

    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    for idx, label, color in zip(CLASS_INDICES, CLASS_LABELS, CLASS_COLORS, strict=True):
        auc_val = float(per_class[label])
        if np.isnan(auc_val):
            continue
        binary_true = (true_arr == idx).astype(np.int64)
        fpr, tpr, _ = roc_curve(binary_true, probs_arr[:, idx])
        ax.plot(fpr, tpr, color=color, linewidth=2.0, label=f"{label} (AUC = {auc_val:.4f})")

    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color="#777777",
        linewidth=1.5,
        label="Véletlen (AUC = 0.5000)",
    )

    macro_str = f"{macro_auc:.4f}" if np.isfinite(macro_auc) else "N/A"
    ax.set_title(f"{title}\n(Macro OvR ROC-AUC = {macro_str})", fontsize=12.5, pad=10)
    ax.set_xlabel("False Positive Rate (1 − Specificitás)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Szenzitivitás)", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_test_model_comparison(
    model_results: list[dict[str, object]],
    output_path: Path,
    target_accuracy: float = 0.80,
) -> Path:
    """Csoportosított oszlopdiagram a teszt Pontosság (%) és Macro F1 (×100%) összehasonlításához.

    Args:
        model_results: Modell-eredmények listája `"name"`, `"accuracy"` és `"macro_f1"` kulcsokkal.
        output_path: A mentendő PNG fájl útvonala.
        target_accuracy: Piros szaggatott célvonal értéke 0..1 skálán (alapértelmezett: 0.80).

    Returns:
        A lementett PNG ábra útvonala (`Path`).

    Raises:
        ValueError: Ha `model_results` üres vagy hiányoznak a kötelező kulcsok.
    """
    if not model_results:
        raise ValueError("A model_results lista nem lehet üres.")

    names: list[str] = []
    accuracies_pct: list[float] = []
    macro_f1_pct: list[float] = []
    for entry in model_results:
        if "name" not in entry or "accuracy" not in entry or "macro_f1" not in entry:
            raise ValueError("Minden elemnek tartalmaznia kell a 'name', 'accuracy' és 'macro_f1' kulcsokat.")
        names.append(str(entry["name"]))
        accuracies_pct.append(float(entry["accuracy"]) * 100.0)
        macro_f1_pct.append(float(entry["macro_f1"]) * 100.0)

    x = np.arange(len(names), dtype=np.float64)
    width = 0.34
    target_pct = target_accuracy * 100.0

    fig, ax = plt.subplots(figsize=(max(9.0, len(names) * 2.3), 5.8))
    bars_acc = ax.bar(
        x - width / 2,
        accuracies_pct,
        width=width,
        color="#4c78a8",
        label="Teszt Pontosság (%)",
        zorder=3,
    )
    bars_f1 = ax.bar(
        x + width / 2,
        macro_f1_pct,
        width=width,
        color="#f58518",
        label="Teszt Macro F1 (×100%)",
        zorder=3,
    )

    ax.axhline(
        target_pct,
        color="#d62728",
        linestyle="--",
        linewidth=2.0,
        label=f"{target_pct:.0f}% cél",
        zorder=4,
    )

    for bars in (bars_acc, bars_f1):
        for bar in bars:
            height = float(bar.get_height())
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color="#222222",
                zorder=5,
            )

    ax.set_title("Végső modell-összehasonlítás a független teszthalmazon", fontsize=13, pad=12)
    ax.set_ylabel("Érték (%)", fontsize=11)
    ax.set_xticks(x, labels=names, fontsize=10)
    ax.set_ylim(0.0, 112.0)
    ax.set_yticks(range(0, 101, 10))
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=9.5)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
