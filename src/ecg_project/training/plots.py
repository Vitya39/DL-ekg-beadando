"""Tanítási görbék és epochonkénti pontosság ábrázolása."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_accuracy_per_epoch(
    history: dict[str, list[float]],
    output_path: Path,
    target_accuracy: float = 0.80,
    title: str = "Pontosság alakulása epochonként (1D CNN)",
) -> Path:
    """Epochonkénti train és val pontosság ábra 80%-os célvonallal és értékkiiírással.

    Args:
        history: Tanítási történet `train_acc` és `val_acc` kulcsokkal (0..1 tartományban).
        output_path: Mentendő PNG fájl útvonala.
        target_accuracy: Referenciavonal értéke 0..1 skálán (alapértelmezett: 0.80).
        title: Az ábra címe.

    Returns:
        A lementett ábra útvonala (`Path`).

    Raises:
        ValueError: Ha a `train_acc` vagy `val_acc` üres vagy eltérő hosszúságú.
    """
    train_acc = history.get("train_acc", [])
    val_acc = history.get("val_acc", [])
    if not train_acc or not val_acc or len(train_acc) != len(val_acc):
        raise ValueError("A history 'train_acc' és 'val_acc' listáinak nem üresnek és azonos hosszúnak kell lenniük.")

    epochs = list(range(1, len(val_acc) + 1))
    train_pct = [value * 100.0 for value in train_acc]
    val_pct = [value * 100.0 for value in val_acc]
    target_pct = target_accuracy * 100.0

    fig_width = max(11.5, len(epochs) * 0.6)
    fig, ax = plt.subplots(figsize=(fig_width, 5.8))

    ax.axhline(
        target_pct,
        color="#d62728",
        linestyle="--",
        linewidth=2.0,
        label=f"{target_pct:.0f}% cél",
        zorder=2,
    )
    ax.plot(
        epochs,
        train_pct,
        marker="o",
        markersize=5,
        linewidth=1.8,
        color="#4c78a8",
        alpha=0.85,
        label="Tanító pontosság (train)",
        zorder=3,
    )
    ax.plot(
        epochs,
        val_pct,
        marker="o",
        markersize=6,
        linewidth=2.2,
        color="#f58518",
        label="Validációs pontosság (val)",
        zorder=4,
    )

    for idx, (epoch, val_value) in enumerate(zip(epochs, val_pct, strict=True)):
        offset_y = 10 if idx % 2 == 0 else -15
        va = "bottom" if offset_y > 0 else "top"
        ax.annotate(
            f"{val_value:.1f}%",
            xy=(epoch, val_value),
            xytext=(0, offset_y),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.5,
            fontweight="bold",
            color="#b85d00",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
            zorder=5,
        )

    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Pontosság (%)", fontsize=11)
    ax.set_xticks(epochs)
    ax.set_xlim(0.4, len(epochs) + 0.6)
    ax.set_ylim(0.0, 105.0)
    ax.set_yticks(range(0, 101, 10))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_learning_curves(history: dict[str, list[float]], output_path: Path) -> Path:
    """1x2 tanulási görbe ábra: bal oldalon train/val loss, jobb oldalon val Macro F1.

    Args:
        history: Tanítási történet `train_loss`, `val_loss`, `val_macro_f1` kulcsokkal.
        output_path: Mentendő PNG fájl útvonala.

    Returns:
        A lementett ábra útvonala (`Path`).

    Raises:
        ValueError: Ha a szükséges metrikalisták üresek vagy eltérő hosszúságúak.
    """
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    val_f1 = history.get("val_macro_f1", [])
    if not train_loss or len(train_loss) != len(val_loss) or len(train_loss) != len(val_f1):
        raise ValueError(
            "A history 'train_loss', 'val_loss' és 'val_macro_f1' listáinak "
            "nem üresnek és azonos hosszúnak kell lenniük."
        )

    epochs = list(range(1, len(train_loss) + 1))
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(12.0, 4.8))

    ax_loss.plot(epochs, train_loss, marker="o", linewidth=1.8, color="#4c78a8", label="Train loss")
    ax_loss.plot(epochs, val_loss, marker="o", linewidth=2.0, color="#f58518", label="Val loss")
    ax_loss.set_title("Veszteség (Loss)", fontsize=12)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.set_xticks(epochs)
    ax_loss.grid(True, linestyle=":", alpha=0.5)
    ax_loss.legend(loc="upper right")

    ax_f1.plot(epochs, val_f1, marker="o", linewidth=2.0, color="#2ca02c", label="Val Macro F1")
    ax_f1.set_title("Validációs Macro F1", fontsize=12)
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Macro F1")
    ax_f1.set_xticks(epochs)
    ax_f1.set_ylim(0.0, 1.05)
    ax_f1.grid(True, linestyle=":", alpha=0.5)
    ax_f1.legend(loc="lower right")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
