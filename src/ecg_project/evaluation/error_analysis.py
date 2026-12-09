"""Hibaelemzés a teszthalmaz predikcióin: konfúziós párok, hossz szerinti bontás és ábrák."""

from math import ceil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import wfdb

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecg_project.data.physionet import load_physionet_record
from ecg_project.preprocessing.signal import extract_window, preprocess_signal

PROB_COLUMNS: tuple[str, ...] = ("prob_N", "prob_O", "prob_A", "prob_noisy")
DURATION_BUCKETS: tuple[str, ...] = ("<15s", "15-35s", "35-45s", ">45s")


def _require_columns(df: pd.DataFrame, required: set[str], context: str) -> None:
    """Ellenőrzi, hogy a DataFrame tartalmazza-e a szükséges oszlopokat."""
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Hiányzó oszlop(ok) a(z) {context} bemenetből: {missing}")


def _assign_duration_bucket(duration_sec: float) -> str:
    """Besorolja a felvétel hosszát (mp) az előre rögzített időintervallumok egyikébe."""
    if duration_sec < 15.0:
        return "<15s"
    if duration_sec < 35.0:
        return "15-35s"
    if duration_sec <= 45.0:
        return "35-45s"
    return ">45s"


def _get_record_duration_sec(record_path: Path) -> float:
    """Kiolvas egy PhysioNet WFDB felvétel hosszát másodpercben (fejlécből, fallbackkel)."""
    base_path = Path(record_path)
    if base_path.suffix.lower() in {".mat", ".hea"}:
        base_path = base_path.with_suffix("")

    hea_path = base_path.with_suffix(".hea")
    if hea_path.is_file():
        header = wfdb.read_header(base_path)
        if header.n_frames is not None and header.fs > 0:
            return float(header.n_frames) / float(header.fs)

    signal, fs = load_physionet_record(base_path)
    return float(len(signal)) / float(fs)


def summarize_confusion_pairs(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Összegzi a tévesztett osztálypárokat gyakoriság szerint csökkenő sorrendben.

    Args:
        predictions_df: Predikciós tábla `true_label` és `pred_label` oszlopokkal.

    Returns:
        DataFrame `["true_label", "pred_label", "count", "share_of_errors_pct"]` oszlopokkal.
    """
    _require_columns(predictions_df, {"true_label", "pred_label"}, "summarize_confusion_pairs")
    errors = predictions_df.loc[
        predictions_df["true_label"].astype(str) != predictions_df["pred_label"].astype(str)
    ]
    if errors.empty:
        return pd.DataFrame(
            columns=["true_label", "pred_label", "count", "share_of_errors_pct"]
        )

    grouped = (
        errors.groupby(["true_label", "pred_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    total_errors = int(grouped["count"].sum())
    grouped["share_of_errors_pct"] = (grouped["count"] / total_errors) * 100.0
    grouped = grouped.sort_values(
        by=["count", "true_label", "pred_label"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    return grouped


def analyze_errors_by_duration(predictions_df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Felvételhossz szerinti bontásban számolja a pontosságot és a hibaarányt.

    Args:
        predictions_df: Predikciós tábla `record_id` és `correct` oszlopokkal.
        raw_dir: A nyers PhysioNet 2017 WFDB fájlokat tartalmazó könyvtár.

    Returns:
        DataFrame `["bucket", "count", "accuracy", "error_rate_pct"]` oszlopokkal
        a `["<15s", "15-35s", "35-45s", ">45s"]` sorrendben.
    """
    _require_columns(predictions_df, {"record_id", "correct"}, "analyze_errors_by_duration")
    raw_root = Path(raw_dir)

    buckets = [
        _assign_duration_bucket(_get_record_duration_sec(raw_root / str(record_id)))
        for record_id in predictions_df["record_id"].astype(str)
    ]
    work_df = pd.DataFrame(
        {
            "bucket": buckets,
            "correct": predictions_df["correct"].astype(bool).to_numpy(),
        }
    )

    rows: list[dict[str, object]] = []
    for bucket in DURATION_BUCKETS:
        subset = work_df.loc[work_df["bucket"] == bucket]
        count = len(subset)
        if count > 0:
            accuracy = float(subset["correct"].mean())
            error_rate_pct = (1.0 - accuracy) * 100.0
        else:
            accuracy = 0.0
            error_rate_pct = 0.0
        rows.append(
            {
                "bucket": bucket,
                "count": count,
                "accuracy": accuracy,
                "error_rate_pct": error_rate_pct,
            }
        )

    return pd.DataFrame(rows, columns=["bucket", "count", "accuracy", "error_rate_pct"])


def find_high_confidence_errors(
    predictions_df: pd.DataFrame,
    min_confidence: float = 0.80,
    top_k: int = 10,
) -> pd.DataFrame:
    """Kigyűjti a legmagasabb konfidenciájú tévesztéseket.

    Args:
        predictions_df: Predikciós tábla a 4 osztály valószínűségével és `correct` oszloppal.
        min_confidence: Minimális maximális osztályvalószínűség (`0.0 <= min_confidence <= 1.0`).
        top_k: Legfeljebb ennyi legbiztosabb tévesztést ad vissza (> 0).

    Returns:
        Csökkenő `confidence` szerint rendezett DataFrame a kiválasztott tévesztésekkel.
    """
    _require_columns(
        predictions_df,
        {"record_id", "true_label", "pred_label", "correct", *PROB_COLUMNS},
        "find_high_confidence_errors",
    )
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError("A min_confidence értékének [0.0, 1.0] közé kell esnie.")
    if top_k <= 0:
        raise ValueError("A top_k értékének pozitívnak kell lennie.")

    errors = predictions_df.loc[~predictions_df["correct"].astype(bool)].copy()
    if errors.empty:
        errors["confidence"] = pd.Series(dtype=np.float64)
        return errors.reset_index(drop=True)

    errors["confidence"] = errors[list(PROB_COLUMNS)].max(axis=1).astype(np.float64)
    filtered = errors.loc[errors["confidence"] >= min_confidence]
    return (
        filtered.sort_values(by=["confidence", "record_id"], ascending=[False, True])
        .head(top_k)
        .reset_index(drop=True)
    )


def plot_error_rate_by_duration(duration_df: pd.DataFrame, output_path: Path) -> Path:
    """Oszlopdiagramot készít a hibaarányról (%) és mintaszámról felvételhossz szerint.

    Args:
        duration_df: Az `analyze_errors_by_duration` kimeneti táblája.
        output_path: A mentendő PNG fájl útvonala.

    Returns:
        A lementett PNG ábra útvonala.
    """
    _require_columns(
        duration_df,
        {"bucket", "count", "error_rate_pct"},
        "plot_error_rate_by_duration",
    )
    if duration_df.empty:
        raise ValueError("A duration_df nem lehet üres.")

    buckets = duration_df["bucket"].astype(str).tolist()
    counts = duration_df["count"].astype(int).tolist()
    error_rates = duration_df["error_rate_pct"].astype(float).tolist()

    x = np.arange(len(buckets), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    bars = ax.bar(x, error_rates, width=0.55, color="#e45756", edgecolor="#9e2a2b", zorder=3)

    max_err = max(error_rates, default=0.0)
    y_upper = min(100.0, max(30.0, max_err * 1.28 + 5.0))
    ax.set_ylim(0.0, y_upper)

    for bar, err_val, count in zip(bars, error_rates, counts, strict=True):
        ax.annotate(
            f"{err_val:.1f}%\n(n={count})",
            xy=(bar.get_x() + bar.get_width() / 2.0, err_val),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#222222",
        )

    ax.set_title("Teszthalmaz hibaarány felvételhossz szerint", fontsize=12.5, pad=12)
    ax.set_xlabel("Felvétel hossza", fontsize=11)
    ax.set_ylabel("Hibaarány (%)", fontsize=11)
    ax.set_xticks(x, labels=buckets, fontsize=10.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.55, zorder=0)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_high_confidence_errors(
    errors_df: pd.DataFrame,
    raw_dir: Path,
    preprocess_cfg: dict[str, Any],
    output_path: Path,
    max_examples: int = 4,
) -> Path:
    """2x2-es rácson ábrázolja a legmagasabb konfidenciájú tévesztések 9 mp-es jelét.

    Args:
        errors_df: Magas konfidenciájú tévesztések táblája (`find_high_confidence_errors`).
        raw_dir: A nyers PhysioNet 2017 könyvtár útvonala.
        preprocess_cfg: A `configs/preprocessing.yaml` betöltött szótára.
        output_path: A mentendő PNG fájl útvonala.
        max_examples: Legfeljebb ennyi példa jelenik meg (alapértelmezett: 4).

    Returns:
        A lementett PNG ábra útvonala.
    """
    _require_columns(
        errors_df,
        {"record_id", "true_label", "pred_label"},
        "plot_high_confidence_errors",
    )
    if max_examples <= 0:
        raise ValueError("A max_examples értékének pozitívnak kell lennie.")
    if errors_df.empty:
        raise ValueError("Az errors_df nem tartalmaz megjeleníthető tévesztést.")

    subset = errors_df.head(max_examples).reset_index(drop=True)
    sig_cfg = preprocess_cfg["signal"]
    target_fs = float(sig_cfg["target_fs"])
    lowcut = float(sig_cfg["bandpass_low_hz"])
    highcut = float(sig_cfg["bandpass_high_hz"])
    filter_order = int(sig_cfg["filter_order"])
    norm_method = str(sig_cfg["norm_method"])
    norm_eps = float(sig_cfg["norm_eps"])
    clip_raw = sig_cfg.get("clip_value")
    clip_value = float(clip_raw) if clip_raw is not None else None

    window_sec = float(preprocess_cfg["windowing"]["window_sec"])
    window_samples = round(window_sec * target_fs)

    n_items = len(subset)
    ncols = 2 if n_items > 1 else 1
    nrows = ceil(n_items / ncols)
    fig, axes_grid = plt.subplots(
        nrows,
        ncols,
        figsize=(6.2 * ncols, 3.6 * nrows),
        squeeze=False,
    )
    axes = axes_grid.ravel()
    raw_root = Path(raw_dir)
    time_axis = np.arange(window_samples, dtype=np.float32) / target_fs

    for idx, row in subset.iterrows():
        ax = axes[int(idx)]
        record_id = str(row["record_id"])
        raw_signal, orig_fs = load_physionet_record(raw_root / record_id)
        processed = preprocess_signal(
            raw_signal,
            orig_fs=orig_fs,
            target_fs=target_fs,
            lowcut=lowcut,
            highcut=highcut,
            filter_order=filter_order,
            norm_method=norm_method,  # type: ignore[arg-type]
            norm_eps=norm_eps,
            clip_value=clip_value,
        )
        window = extract_window(processed, window_samples=window_samples, mode="center")

        if "confidence" in row and pd.notna(row["confidence"]):
            conf = float(row["confidence"])
        elif all(col in row for col in PROB_COLUMNS):
            conf = float(max(float(row[col]) for col in PROB_COLUMNS))
        else:
            conf = float("nan")

        conf_str = f"{conf * 100:.1f}%" if np.isfinite(conf) else "N/A"
        ax.plot(time_axis, window, color="#1f77b4", linewidth=0.9)
        ax.set_title(
            f"{record_id} | {row['true_label']} -> {row['pred_label']} ({conf_str})",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Idő (mp)", fontsize=9.5)
        ax.set_ylabel("Amplitúdó (norm.)", fontsize=9.5)
        ax.set_xlim(0.0, window_sec)
        ax.grid(True, linestyle=":", alpha=0.5)

    for extra_ax in axes[n_items:]:
        extra_ax.set_visible(False)

    fig.suptitle(
        "Legmagasabb konfidenciájú tévesztések (előfeldolgozott 9 mp ablak)",
        fontsize=13,
        y=0.98,
    )
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
