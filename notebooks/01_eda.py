# %% [markdown]
# # 01 – Feltáró adatelemzés (EDA): PhysioNet/CinC Challenge 2017
#
# Ez a fájl a **Zed beépített REPL** (`# %%` cellák) formátumát használja,
# de önálló Python-scriptként is futtatható (`python notebooks/01_eda.py`).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wfdb
from tqdm import tqdm

def find_project_root(
    start: Path | None = None,
    marker: str = "pyproject.toml",
) -> Path:
    """Megkeresi a projekt gyökérkönyvtárát a megadott jelzőfájl alapján."""
    if start is None:
        start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    start = start.resolve()
    if start.is_file():
        start = start.parent

    for directory in (start, *start.parents):
        if (directory / marker).is_file():
            return directory

    raise FileNotFoundError(
        f"Nem található '{marker}' fájl a '{start}' könyvtárban vagy annak szüleiben."
    )

PROJECT_ROOT = find_project_root()
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRAINING_DIR = RAW_DIR / "training2017"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES: dict[str, str] = {
    "N": "Normal (N)",
    "A": "AFib (A)",
    "O": "Other (O)",
    "~": "Noisy (~)",
}

print(f"Projekt gyökér: {PROJECT_ROOT}")
print(f"PyTorch verzió: {torch.__version__}")
print(f"CUDA elérhető:  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU eszköz:     {torch.cuda.get_device_name(0)}")

# %% [markdown]
# ## 1. Címkefájlok betöltése és összehasonlítása (`REFERENCE.csv` vs `REFERENCE-v3.csv`)

# %%
ref_v1_path = TRAINING_DIR / "REFERENCE.csv"
ref_v3_path = RAW_DIR / "REFERENCE-v3.csv"

ref_v3 = pd.read_csv(ref_v3_path, header=None, names=["record_id", "label"])
print(f"Összes rekord (REFERENCE-v3.csv): {len(ref_v3)}")

if ref_v1_path.exists():
    ref_v1 = pd.read_csv(ref_v1_path, header=None, names=["record_id", "label_v1"])
    merged = ref_v3.merge(ref_v1, on="record_id", how="outer")
    changed = merged[merged["label"] != merged["label_v1"]]
    print(f"Módosított címkék száma v1 -> v3 között: {len(changed)}")
    if not changed.empty:
        print(
            pd.crosstab(
                changed["label_v1"],
                changed["label"],
                rownames=["v1 (régi)"],
                colnames=["v3 (javított)"],
            )
        )

# %% [markdown]
# ## 2. Osztályeloszlás

# %%
class_counts = ref_v3["label"].value_counts().reindex(["N", "O", "A", "~"])
class_pct = (class_counts / len(ref_v3) * 100).round(2)
summary_classes = pd.DataFrame({"darab": class_counts, "arány (%)": class_pct})
print("\nOsztályeloszlás (REFERENCE-v3.csv):")
print(summary_classes)

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(
    [CLASS_NAMES[k] for k in class_counts.index],
    class_counts.values,
    color=["#2b7bba", "#f0a202", "#d9534f", "#7a7a7a"],
)
for bar, count, pct in zip(bars, class_counts.values, class_pct.values, strict=True):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 60,
        f"{count}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=9,
    )
ax.set_title("PhysioNet 2017 – Osztályeloszlás (REFERENCE-v3)")
ax.set_ylabel("Felvételek száma")
ax.set_ylim(0, class_counts.max() * 1.18)
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "eda_class_distribution.png", dpi=150)
plt.close(fig)

# %% [markdown]
# ## 3. Összes felvétel átvizsgálása (hossz, mintavételezés, hiányzó/hibás értékek, amplitúdó)

# %%
records_meta: list[dict[str, object]] = []
missing_files: list[str] = []

for row in tqdm(ref_v3.itertuples(index=False), total=len(ref_v3), desc="Rekordok elemzése"):
    record_id = str(row.record_id)
    label = str(row.label)
    record_base = TRAINING_DIR / record_id

    if not record_base.with_suffix(".mat").exists() or not record_base.with_suffix(".hea").exists():
        missing_files.append(record_id)
        continue

    rec = wfdb.read_record(record_base, layout="uniform")
    signal = np.asarray(rec.signals.values[:, 0], dtype=np.float64)
    has_nan = bool(np.isnan(signal).any())
    has_inf = bool(np.isinf(signal).any())
    finite_signal = signal[np.isfinite(signal)]

    records_meta.append(
        {
            "record_id": record_id,
            "label": label,
            "fs": float(rec.metadata.fs),
            "n_samples": len(signal),
            "duration_sec": len(signal) / float(rec.metadata.fs),
            "unit": (
                rec.metadata.signals[0].units
                if rec.metadata.signals and rec.metadata.signals[0].units
                else "unknown"
            ),
            "has_nan": has_nan,
            "has_inf": has_inf,
            "is_flat": bool(np.std(finite_signal) < 1e-6) if len(finite_signal) else True,
            "mean": float(np.mean(finite_signal)) if len(finite_signal) else np.nan,
            "std": float(np.std(finite_signal)) if len(finite_signal) else np.nan,
            "min": float(np.min(finite_signal)) if len(finite_signal) else np.nan,
            "max": float(np.max(finite_signal)) if len(finite_signal) else np.nan,
            # Egyszerű polaritás-indikátor: pozitív R-csúcsoknál jellemzően |max - median| > |min - median|
            "peak_asymmetry": float(
                (np.percentile(finite_signal, 99) - np.median(finite_signal))
                - (np.median(finite_signal) - np.percentile(finite_signal, 1))
            )
            if len(finite_signal)
            else np.nan,
        }
    )

meta_df = pd.DataFrame(records_meta)
print(f"\nHiányzó fájlok száma: {len(missing_files)}")
print(f"Egyedi mintavételezési frekvenciák (Hz): {meta_df['fs'].unique().tolist()}")
print(f"Egyedi mértékegységek: {meta_df['unit'].unique().tolist()}")
print(f"NaN-t tartalmazó felvételek: {int(meta_df['has_nan'].sum())}")
print(f"Inf-et tartalmazó felvételek: {int(meta_df['has_inf'].sum())}")
print(f"Lapos (zéró szórású) felvételek: {int(meta_df['is_flat'].sum())}")
print(
    f"Negatív peak_asymmetry arány (potenciálisan invertált jelek): "
    f"{(meta_df['peak_asymmetry'] < 0).mean() * 100:.1f}%"
)

# %% [markdown]
# ## 4. Felvételek hosszának eloszlása (összesítve és osztályonként)

# %%
print("\nFelvételek hossza (másodperc) – összesített statisztika:")
print(meta_df["duration_sec"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(2))

print("\nFelvételek hossza (másodperc) – osztályonként:")
duration_by_class = (
    meta_df.groupby("label")["duration_sec"]
    .agg(["count", "min", "median", "mean", "max"])
    .reindex(["N", "O", "A", "~"])
    .round(2)
)
print(duration_by_class)

print("\nRövid (<15s) és hosszú (>45s) felvételek aránya osztályonként (%):")
length_buckets = pd.cut(
    meta_df["duration_sec"],
    bins=[0, 15, 35, 45, 100],
    labels=["<15s", "15-35s", "35-45s", ">45s"],
)
print(
    (
        pd.crosstab(meta_df["label"], length_buckets, normalize="index").reindex(["N", "O", "A", "~"])
        * 100
    ).round(1)
)

fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
bins = np.arange(0, 66, 2.5)
class_styles = [
    ("N", "#2b7bba"),
    ("O", "#f0a202"),
    ("A", "#d9534f"),
    ("~", "#7a7a7a"),
]

for ax, (label, color) in zip(axes.flat, class_styles, strict=True):
    subset = meta_df.loc[meta_df["label"] == label, "duration_sec"]
    ax.hist(subset, bins=bins, color=color, edgecolor="white", alpha=0.85)
    ax.axvline(
        subset.median(),
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        label=f"Medián: {subset.median():.1f} s",
    )
    ax.set_title(f"{CLASS_NAMES[label]} (n = {len(subset)})")
    ax.set_ylabel("Darabszám")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

for ax in axes[1, :]:
    ax.set_xlabel("Időtartam (másodperc)")

fig.suptitle("Felvételek hosszának eloszlása osztályonként (darabszám)", fontsize=12)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "eda_duration_by_class.png", dpi=150)
plt.close(fig)

# %% [markdown]
# ## 5. Amplitúdó-statisztikák és mintafelvételek vizualizációja

# %%
print("\nAmplitúdó statisztikák (mV):")
print(meta_df[["mean", "std", "min", "max"]].describe().round(3))

fig, axes = plt.subplots(4, 1, figsize=(14, 8), sharex=True)
window_sec = 30.0

for ax, label in zip(axes, ["N", "A", "O", "~"], strict=True):
    class_rows = meta_df.loc[meta_df["label"] == label]
    long_enough = class_rows.loc[class_rows["duration_sec"] >= window_sec]
    sample_row = (long_enough if not long_enough.empty else class_rows).iloc[0]
    rec = wfdb.read_record(TRAINING_DIR / str(sample_row["record_id"]), layout="uniform")
    sig = rec.signals.values[:, 0]
    n_pts = min(len(sig), int(window_sec * rec.metadata.fs))
    t = np.arange(n_pts) / rec.metadata.fs

    ax.plot(t, sig[:n_pts], linewidth=0.7, color="#1f4e79")
    ax.set_ylabel("mV")
    ax.set_title(f"{CLASS_NAMES[label]} – rekord: {sample_row['record_id']}")
    ax.grid(True, linestyle="--", alpha=0.35)

axes[-1].set_xlabel("Idő (másodperc)")
fig.suptitle(f"PhysioNet 2017 – {int(window_sec)} másodperces mintajelek osztályonként", fontsize=12)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "eda_sample_waveforms.png", dpi=150)
plt.close(fig)

print(f"\nÁbrák elmentve ide: {FIGURES_DIR}")
