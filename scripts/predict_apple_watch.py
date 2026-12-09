"""CLI script az Apple Watch külső EKG-felvételek többmodelles kiértékeléséhez."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecg_project.data.apple_watch import load_apple_watch_csv
from ecg_project.evaluation.inference import (
    MODEL_ORDER,
    load_all_models,
    predict_signal_all_models,
)
from ecg_project.evaluation.metrics import CLASS_LABELS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESS_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"
OUTPUT_JSON = PROJECT_ROOT / "reports" / "apple_watch_predictions.json"
OUTPUT_PLOT = PROJECT_ROOT / "reports" / "figures" / "apple_watch_model_probs.png"

CLASS_COLORS: tuple[str, ...] = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")
SHORT_MODEL_LABELS: dict[str, str] = {
    "1D ResNet + BiGRU": "1D ResNet\n+ BiGRU",
    "2D Spectrogram ResNet18": "2D Spectrogram\nResNet18",
    "Baseline (RandomForest)": "Baseline\n(RandomForest)",
    "Simple 1D CNN": "Simple\n1D CNN",
}


def plot_apple_watch_model_probs(
    mean_probs_by_model: dict[str, dict[str, float]],
    num_recordings: int,
    output_path: Path,
) -> Path:
    """Csoportosított oszlopdiagram az Apple Watch felvételek átlagos osztályvalószínűségeiről."""
    model_names = [name for name in MODEL_ORDER if name in mean_probs_by_model]
    x = np.arange(len(model_names), dtype=np.float64)
    width = 0.19
    offsets = (np.arange(len(CLASS_LABELS), dtype=np.float64) - 1.5) * width

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for offset, label, color in zip(offsets, CLASS_LABELS, CLASS_COLORS, strict=True):
        values_pct = [mean_probs_by_model[name][label] * 100.0 for name in model_names]
        bars = ax.bar(
            x + offset,
            values_pct,
            width=width,
            color=color,
            label=f"Osztály: {label}",
            zorder=3,
        )
        for bar in bars:
            height = float(bar.get_height())
            if height >= 1.0:
                ax.annotate(
                    f"{height:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2.0, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#222222",
                    zorder=5,
                )

    ax.set_title(
        f"Átlagos prediktált osztályvalószínűségek Apple Watch felvételeken (n={num_recordings})",
        fontsize=12.5,
        pad=12,
    )
    ax.set_ylabel("Átlagos valószínűség (%)", fontsize=11)
    ax.set_xticks(x, labels=[SHORT_MODEL_LABELS.get(m, m) for m in model_names], fontsize=10)
    ax.set_ylim(0.0, 112.0)
    ax.set_yticks(range(0, 101, 10))
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.legend(loc="upper right", ncol=4, frameon=True, fontsize=9.5)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    """Lefuttatja mind a 4 modellt a `data/external/*.csv` Apple Watch felvételeken."""
    with PREPROCESS_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        preprocess_cfg = yaml.safe_load(handle)

    csv_files = sorted(EXTERNAL_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Nem található Apple Watch CSV fájl itt: {EXTERNAL_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eszköz: {device} | Apple Watch felvételek: {len(csv_files)} db")
    models = load_all_models(device=device, project_root=PROJECT_ROOT)

    recordings_payload: list[dict[str, object]] = []
    prob_accumulator: dict[str, dict[str, list[float]]] = {
        name: {label: [] for label in CLASS_LABELS} for name in MODEL_ORDER
    }
    agreement_counts: dict[str, int] = {name: 0 for name in MODEL_ORDER}
    comparable_count = 0

    col_headers = [
        f"{'Fájl':<22}",
        f"{'Hossz':>7}",
        f"{'Apple -> Címke':<22}",
        *[f"{name:<23}" for name in MODEL_ORDER],
    ]
    header_line = " | ".join(col_headers)
    print("\n" + header_line)
    print("-" * len(header_line))

    for csv_path in csv_files:
        record = load_apple_watch_csv(csv_path)
        duration_sec = float(len(record.signal) / record.fs)
        _, preds = predict_signal_all_models(
            record.signal,
            orig_fs=record.fs,
            models=models,
            preprocess_cfg=preprocess_cfg,
            device=device,
        )

        if record.mapped_label is not None:
            comparable_count += 1

        model_cells: list[str] = []
        for name in MODEL_ORDER:
            entry = preds[name]
            pred_label = str(entry["pred_label"])
            confidence = float(entry["confidence"])
            probs = entry["probs"]
            assert isinstance(probs, dict)

            for label in CLASS_LABELS:
                prob_accumulator[name][label].append(float(probs[label]))
            if record.mapped_label is not None and pred_label == record.mapped_label:
                agreement_counts[name] += 1

            model_cells.append(f"{pred_label} ({confidence * 100:5.1f}%)".ljust(23))

        apple_str = f"{record.apple_classification or 'N/A'} -> {record.mapped_label or '?'}"
        row_cells = [
            f"{record.filename:<22}",
            f"{duration_sec:>6.1f}s",
            f"{apple_str:<22}",
            *model_cells,
        ]
        print(" | ".join(row_cells))

        recordings_payload.append(
            {
                "filename": record.filename,
                "fs": record.fs,
                "unit": record.unit,
                "num_samples": len(record.signal),
                "duration_sec": round(duration_sec, 2),
                "apple_classification": record.apple_classification,
                "mapped_label": record.mapped_label,
                "predictions": preds,
            }
        )

    mean_probs_by_model: dict[str, dict[str, float]] = {}
    model_summary: dict[str, dict[str, object]] = {}
    print("\n--- Összesítés modell szerint ---")
    for name in MODEL_ORDER:
        mean_probs = {
            label: float(np.mean(prob_accumulator[name][label])) for label in CLASS_LABELS
        }
        mean_probs_by_model[name] = mean_probs
        agreed = agreement_counts[name]
        agreement_rate = float(agreed / comparable_count) if comparable_count > 0 else 0.0
        model_summary[name] = {
            "agreement_with_apple": agreed,
            "comparable_recordings": comparable_count,
            "agreement_rate": agreement_rate,
            "mean_probs": mean_probs,
        }
        print(
            f"  {name:<24} | Egyezés Apple címkével: {agreed}/{comparable_count} "
            f"({agreement_rate * 100:5.1f}%) | Átlag P(N)={mean_probs['N'] * 100:5.1f}%"
        )

    output_payload = {
        "num_recordings": len(recordings_payload),
        "device": str(device),
        "model_order": MODEL_ORDER,
        "model_summary": model_summary,
        "recordings": recordings_payload,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_JSON.open("w", encoding="utf-8") as handle:
        json.dump(output_payload, handle, indent=2, ensure_ascii=False)

    plot_apple_watch_model_probs(mean_probs_by_model, len(recordings_payload), OUTPUT_PLOT)
    print(f"\nPredikciók elmentve: {OUTPUT_JSON}")
    print(f"Ábra elmentve:       {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
