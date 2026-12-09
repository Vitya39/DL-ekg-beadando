"""CLI script a klasszikus ML baseline tanításához és validációs kiértékeléséhez."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ecg_project.data.physionet import LABEL_TO_IDX, load_physionet_record
from ecg_project.evaluation.metrics import compute_classification_metrics, format_metrics_report
from ecg_project.features.ecg_features import FEATURE_NAMES, extract_ecg_features
from ecg_project.models.baseline import build_baseline_pipeline
from ecg_project.preprocessing.signal import preprocess_signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
DEFAULT_SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "splits.csv"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training2017"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "reports" / "baseline_val_metrics.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "checkpoints" / "baseline_rf.joblib"


def load_feature_matrix(
    splits_df: pd.DataFrame,
    raw_dir: Path,
    preprocess_cfg: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    """Betölti a rekordokat, előfeldolgozza őket, és kinyeri a jellemzőmátrixot.

    Args:
        splits_df: Legalább `record_id` és `label` oszlopokat tartalmazó `DataFrame`.
        raw_dir: A nyers PhysioNet 2017 WFDB fájlok könyvtára.
        preprocess_cfg: Az előfeldolgozási konfiguráció (teljes YAML vagy annak `"signal"` része).

    Returns:
        `(X, y)` pár, ahol `X` alakja `(N, len(FEATURE_NAMES))` (`float32`),
        `y` pedig `(N,)` alakú `int64` osztályindex tömb.
    """
    sig_cfg = preprocess_cfg.get("signal", preprocess_cfg)
    assert isinstance(sig_cfg, dict)

    target_fs = float(sig_cfg["target_fs"])
    lowcut = float(sig_cfg["bandpass_low_hz"])
    highcut = float(sig_cfg["bandpass_high_hz"])
    filter_order = int(sig_cfg["filter_order"])
    norm_method = str(sig_cfg["norm_method"])
    norm_eps = float(sig_cfg["norm_eps"])
    clip_raw = sig_cfg.get("clip_value")
    clip_value = float(clip_raw) if clip_raw is not None else None

    records = list(
        zip(splits_df["record_id"].astype(str), splits_df["label"].astype(str), strict=True)
    )
    features_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for record_id, label in tqdm(records, desc="Jellemzők kinyerése", unit="rec"):
        signal, fs = load_physionet_record(raw_dir / record_id)
        processed = preprocess_signal(
            signal,
            orig_fs=fs,
            target_fs=target_fs,
            lowcut=lowcut,
            highcut=highcut,
            filter_order=filter_order,
            norm_method=norm_method,  # type: ignore[arg-type]
            norm_eps=norm_eps,
            clip_value=clip_value,
        )
        features_list.append(extract_ecg_features(processed, fs=target_fs))
        labels_list.append(LABEL_TO_IDX[label])

    x_matrix = np.vstack(features_list).astype(np.float32)
    y_vector = np.asarray(labels_list, dtype=np.int64)
    return x_matrix, y_vector


def main() -> None:
    """Betanítja a baseline modellt a `train` halmazon és kiértékeli a `val` halmazon."""
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    splits_df = pd.read_csv(DEFAULT_SPLITS_CSV)
    train_df = splits_df.loc[splits_df["split"] == "train"]
    val_df = splits_df.loc[splits_df["split"] == "val"]

    print(f"Train rekordok: {len(train_df)} | Val rekordok: {len(val_df)}")
    x_train, y_train = load_feature_matrix(train_df, DEFAULT_RAW_DIR, config)
    x_val, y_val = load_feature_matrix(val_df, DEFAULT_RAW_DIR, config)

    pipeline = build_baseline_pipeline(seed=int(config["seed"]))
    pipeline.fit(x_train, y_train)
    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, DEFAULT_MODEL_PATH)
    y_pred = pipeline.predict(x_val)

    metrics = compute_classification_metrics(y_val, y_pred)
    print("\n--- Baseline (RandomForest) Validációs Eredmények ---")
    print(format_metrics_report(metrics))

    importances = pipeline.named_steps["clf"].feature_importances_
    top_features = [
        {"feature": name, "importance": float(imp)}
        for name, imp in sorted(
            zip(FEATURE_NAMES, importances, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
    ]
    print("\nTop-5 legfontosabb jellemző:")
    for item in top_features:
        print(f"  {item['feature']:<20} {item['importance']:.4f}")

    output_payload = {
        **metrics,
        "top_5_features": top_features,
    }
    DEFAULT_OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with DEFAULT_OUTPUT_JSON.open("w", encoding="utf-8") as out_file:
        json.dump(output_payload, out_file, indent=2, ensure_ascii=False)
    print(f"\nMetrikák elmentve: {DEFAULT_OUTPUT_JSON}")


if __name__ == "__main__":
    main()
