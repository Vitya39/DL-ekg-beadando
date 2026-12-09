"""CLI script a 4 befagyasztott modell egyszeri, végső kiértékeléséhez a teszthalmazon."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from ecg_project.data.physionet import IDX_TO_LABEL, LABEL_TO_IDX, load_physionet_record
from ecg_project.evaluation.metrics import (
    CLASS_INDICES,
    compute_classification_metrics,
    format_metrics_report,
)
from ecg_project.evaluation.test_eval import (
    compute_roc_auc,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_test_model_comparison,
    predict_sliding_windows_probs,
)
from ecg_project.features.ecg_features import extract_ecg_features
from ecg_project.models.baseline import build_baseline_pipeline
from ecg_project.models.cnn1d import SimpleEcgCNN
from ecg_project.models.resnet_bigru import ResNetBiGRU
from ecg_project.models.spectrogram_resnet import SpectrogramResNet18
from ecg_project.preprocessing.signal import preprocess_signal
from ecg_project.training.trainer import preload_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESS_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
CNN1D_CONFIG_PATH = PROJECT_ROOT / "configs" / "train_cnn1d.yaml"
RESNET_BIGRU_CONFIG_PATH = PROJECT_ROOT / "configs" / "train_resnet_bigru.yaml"
RESNET18_CONFIG_PATH = PROJECT_ROOT / "configs" / "train_spectrogram_resnet18.yaml"

SPLITS_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "splits.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training2017"

CNN1D_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "cnn1d_best.pt"
RESNET_BIGRU_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "resnet_bigru_best.pt"
RESNET18_FT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "spectrogram_resnet18_ft_best.pt"
RESNET18_PARTIAL_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "spectrogram_resnet18_partial_specaug_best.pt"
)

RESNET18_VAL_METRICS_PATH = PROJECT_ROOT / "reports" / "spectrogram_resnet18_val_metrics.json"
EXP_VAL_METRICS_PATH = PROJECT_ROOT / "reports" / "val_experiments_metrics.json"

OUTPUT_METRICS_JSON = PROJECT_ROOT / "reports" / "test_evaluation_metrics.json"
OUTPUT_PREDICTIONS_CSV = PROJECT_ROOT / "reports" / "test_predictions_best.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
COMPARISON_PLOT_PATH = FIGURES_DIR / "test_model_comparison.png"
CM_BEST_PLOT_PATH = FIGURES_DIR / "test_confusion_matrix_best.png"
ROC_BEST_PLOT_PATH = FIGURES_DIR / "test_roc_curves_best.png"
CM_RESNET18_PLOT_PATH = FIGURES_DIR / "test_confusion_matrix_resnet18.png"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict)
    return data


def _extract_macro_f1(entry: object) -> float | None:
    """Kiolvas egy validációs Macro F1 értéket `val_sliding` / `val_center` / közvetlen kulcsból."""
    if not isinstance(entry, dict):
        return None
    for nested_key in ("val_sliding", "val_center"):
        nested = entry.get(nested_key)
        if isinstance(nested, dict) and "macro_f1" in nested:
            return float(nested["macro_f1"])
    if "macro_f1" in entry:
        return float(entry["macro_f1"])
    return None


def select_best_resnet18_checkpoint(
    ft_metrics_path: Path = RESNET18_VAL_METRICS_PATH,
    exp_metrics_path: Path = EXP_VAL_METRICS_PATH,
    ft_checkpoint: Path = RESNET18_FT_CHECKPOINT,
    partial_checkpoint: Path = RESNET18_PARTIAL_CHECKPOINT,
) -> tuple[str, Path]:
    """Kiválasztja a `val` Macro F1 alapján jobb 2D Spectrogram ResNet18 checkpointot."""
    ft_val_f1: float | None = None
    if ft_metrics_path.is_file():
        with ft_metrics_path.open("r", encoding="utf-8") as handle:
            ft_payload = json.load(handle)
        ft_val_f1 = _extract_macro_f1(ft_payload.get("fine_tuning"))

    partial_val_f1: float | None = None
    if exp_metrics_path.is_file() and partial_checkpoint.is_file():
        with exp_metrics_path.open("r", encoding="utf-8") as handle:
            exp_payload = json.load(handle)
        candidate = exp_payload.get("resnet18_partial_specaug")
        if candidate is None and isinstance(exp_payload.get("experiments"), dict):
            candidate = exp_payload["experiments"].get("resnet18_partial_specaug")
        partial_val_f1 = _extract_macro_f1(candidate)

    if (
        partial_val_f1 is not None
        and partial_checkpoint.is_file()
        and (ft_val_f1 is None or partial_val_f1 > ft_val_f1)
    ):
        return "partial_specaug", partial_checkpoint
    return "full_ft", ft_checkpoint


def _extract_train_features(
    train_df: pd.DataFrame,
    raw_dir: Path,
    preprocess_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Kinyeri a klasszikus ML baseline tanító jellemzőmátrixát a `train` felosztásból."""
    sig_cfg = preprocess_cfg["signal"]
    target_fs = float(sig_cfg["target_fs"])
    lowcut = float(sig_cfg["bandpass_low_hz"])
    highcut = float(sig_cfg["bandpass_high_hz"])
    filter_order = int(sig_cfg["filter_order"])
    norm_method = str(sig_cfg["norm_method"])
    norm_eps = float(sig_cfg["norm_eps"])
    clip_raw = sig_cfg.get("clip_value")
    clip_value = float(clip_raw) if clip_raw is not None else None

    rows = list(
        zip(train_df["record_id"].astype(str), train_df["label"].astype(str), strict=True)
    )
    features: list[np.ndarray] = []
    labels: list[int] = []
    for record_id, label in tqdm(rows, desc="Baseline train jellemzők", unit="rec"):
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
        features.append(extract_ecg_features(processed, fs=target_fs))
        labels.append(LABEL_TO_IDX[label])

    return np.vstack(features).astype(np.float32), np.asarray(labels, dtype=np.int64)


def _evaluate_baseline(
    train_df: pd.DataFrame,
    test_records: list[tuple[np.ndarray, int]],
    preprocess_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Betanítja a RandomForest baseline-t a `train` halmazon és prediktál a `test` halmazon."""
    target_fs = float(preprocess_cfg["signal"]["target_fs"])
    x_train, y_train = _extract_train_features(train_df, RAW_DIR, preprocess_cfg)
    x_test = np.vstack(
        [extract_ecg_features(signal, fs=target_fs) for signal, _ in test_records]
    ).astype(np.float32)
    y_test = np.asarray([label_idx for _, label_idx in test_records], dtype=np.int64)

    pipeline = build_baseline_pipeline(seed=int(preprocess_cfg["seed"]))
    pipeline.fit(x_train, y_train)
    raw_probs = pipeline.predict_proba(x_test)

    classes = list(pipeline.classes_)
    if classes != CLASS_INDICES:
        aligned = np.zeros((raw_probs.shape[0], len(CLASS_INDICES)), dtype=np.float32)
        for col_idx, cls_idx in enumerate(classes):
            aligned[:, int(cls_idx)] = raw_probs[:, col_idx]
        y_probs = aligned
    else:
        y_probs = raw_probs.astype(np.float32)
    return y_test, y_probs


def _summarize_model(
    key: str,
    name: str,
    chart_name: str,
    y_true: np.ndarray,
    y_probs: np.ndarray,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    """Kiszámítja és kiírja egy modell összes teszt metrikáját."""
    y_pred = y_probs.argmax(axis=1)
    cls_metrics = compute_classification_metrics(y_true, y_pred)
    roc_metrics = compute_roc_auc(y_true, y_probs)
    metrics = {**cls_metrics, **roc_metrics}

    print(f"\n=== {name} (teszt halmaz) ===")
    print(format_metrics_report(cls_metrics))
    print(f"Macro ROC-AUC: {float(roc_metrics['macro_roc_auc']):.4f}")

    return {
        "key": key,
        "name": name,
        "chart_name": chart_name,
        "checkpoint": checkpoint,
        "y_true": y_true,
        "y_probs": y_probs,
        "metrics": metrics,
    }


def _save_best_predictions_csv(
    record_ids: list[str],
    y_true: np.ndarray,
    y_probs: np.ndarray,
    output_path: Path,
) -> Path:
    """Elmenti a legjobb modell rekord-szintű teszt predikcióit későbbi hibaelemzéshez."""
    y_pred = y_probs.argmax(axis=1)
    df = pd.DataFrame(
        {
            "record_id": record_ids,
            "true_label": [IDX_TO_LABEL[int(idx)] for idx in y_true],
            "pred_label": [IDX_TO_LABEL[int(idx)] for idx in y_pred],
            "prob_N": y_probs[:, LABEL_TO_IDX["N"]].astype(np.float64),
            "prob_O": y_probs[:, LABEL_TO_IDX["O"]].astype(np.float64),
            "prob_A": y_probs[:, LABEL_TO_IDX["A"]].astype(np.float64),
            "prob_noisy": y_probs[:, LABEL_TO_IDX["~"]].astype(np.float64),
            "correct": (y_true == y_pred),
        }
    )
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    """Egyszeri végső kiértékelés a független `test` felosztáson mind a 4 modellre."""
    preprocess_cfg = _load_yaml(PREPROCESS_CONFIG_PATH)
    cnn_cfg = _load_yaml(CNN1D_CONFIG_PATH)
    resnet_bigru_cfg = _load_yaml(RESNET_BIGRU_CONFIG_PATH)
    resnet18_cfg = _load_yaml(RESNET18_CONFIG_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Eszköz: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )

    splits_df = pd.read_csv(SPLITS_CSV_PATH)
    train_df = splits_df.loc[splits_df["split"] == "train"]
    test_df = splits_df.loc[splits_df["split"] == "test"]
    test_record_ids = test_df["record_id"].astype(str).tolist()
    print(f"Független teszt felosztás mérete: {len(test_df)} rekord")

    target_fs = float(preprocess_cfg["signal"]["target_fs"])
    window_samples = round(float(preprocess_cfg["windowing"]["window_sec"]) * target_fs)
    stride_samples = round(float(preprocess_cfg["windowing"]["eval_stride_sec"]) * target_fs)

    test_records = preload_split(splits_df, RAW_DIR, "test", preprocess_cfg)

    results: list[dict[str, Any]] = []

    # 1. Baseline (RandomForest)
    y_true_rf, y_probs_rf = _evaluate_baseline(train_df, test_records, preprocess_cfg)
    results.append(
        _summarize_model(
            key="baseline_rf",
            name="Baseline (RandomForest)",
            chart_name="Baseline\n(RandomForest)",
            y_true=y_true_rf,
            y_probs=y_probs_rf,
        )
    )

    # 2. Simple 1D CNN
    cnn_model = SimpleEcgCNN(
        num_classes=int(cnn_cfg["num_classes"]),
        dropout=float(cnn_cfg["dropout"]),
    ).to(device)
    cnn_model.load_state_dict(torch.load(CNN1D_CHECKPOINT, map_location=device, weights_only=True))
    y_true_cnn, y_probs_cnn = predict_sliding_windows_probs(
        cnn_model,
        test_records,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
    )
    results.append(
        _summarize_model(
            key="cnn1d",
            name="Simple 1D CNN",
            chart_name="Simple\n1D CNN",
            y_true=y_true_cnn,
            y_probs=y_probs_cnn,
            checkpoint=CNN1D_CHECKPOINT.relative_to(PROJECT_ROOT).as_posix(),
        )
    )

    # 3. 1D ResNet + BiGRU
    bigru_model = ResNetBiGRU(
        num_classes=int(resnet_bigru_cfg["num_classes"]),
        gru_hidden=int(resnet_bigru_cfg["gru_hidden"]),
        gru_layers=int(resnet_bigru_cfg["gru_layers"]),
        dropout=float(resnet_bigru_cfg["dropout"]),
    ).to(device)
    bigru_model.load_state_dict(
        torch.load(RESNET_BIGRU_CHECKPOINT, map_location=device, weights_only=True)
    )
    y_true_bigru, y_probs_bigru = predict_sliding_windows_probs(
        bigru_model,
        test_records,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
    )
    results.append(
        _summarize_model(
            key="resnet_bigru",
            name="1D ResNet + BiGRU",
            chart_name="1D ResNet\n+ BiGRU",
            y_true=y_true_bigru,
            y_probs=y_probs_bigru,
            checkpoint=RESNET_BIGRU_CHECKPOINT.relative_to(PROJECT_ROOT).as_posix(),
        )
    )

    # 4. 2D Spectrogram ResNet18 (val Macro F1 alapján nyertes variáns)
    resnet18_variant, resnet18_ckpt = select_best_resnet18_checkpoint()
    print(f"\nKiválasztott 2D Spectrogram ResNet18 variáns: {resnet18_variant} ({resnet18_ckpt.name})")
    image_size = (int(resnet18_cfg["image_size"][0]), int(resnet18_cfg["image_size"][1]))
    resnet18_model = SpectrogramResNet18(
        num_classes=int(resnet18_cfg["num_classes"]),
        pretrained=False,
        dropout=float(resnet18_cfg["dropout"]),
        fs=target_fs,
        image_size=image_size,
    ).to(device)
    resnet18_model.load_state_dict(
        torch.load(resnet18_ckpt, map_location=device, weights_only=True)
    )
    y_true_r18, y_probs_r18 = predict_sliding_windows_probs(
        resnet18_model,
        test_records,
        window_samples=window_samples,
        stride_samples=stride_samples,
        device=device,
    )
    resnet18_entry = _summarize_model(
        key="spectrogram_resnet18",
        name=f"2D Spectrogram ResNet18 ({resnet18_variant})",
        chart_name="2D Spectrogram\nResNet18",
        y_true=y_true_r18,
        y_probs=y_probs_r18,
        checkpoint=resnet18_ckpt.relative_to(PROJECT_ROOT).as_posix(),
    )
    results.append(resnet18_entry)

    # Legjobb modell kiválasztása Macro F1 alapján
    best_entry = max(results, key=lambda item: float(item["metrics"]["macro_f1"]))
    print(
        f"\n>>> Legjobb teszt modell (Macro F1): {best_entry['name']} "
        f"(Acc={float(best_entry['metrics']['accuracy']) * 100:.2f}%, "
        f"Macro F1={float(best_entry['metrics']['macro_f1']):.4f}, "
        f"Macro ROC-AUC={float(best_entry['metrics']['macro_roc_auc']):.4f})"
    )

    # JSON összefoglaló mentése
    report_payload = {
        "split": "test",
        "num_records": len(test_records),
        "device": str(device),
        "best_model": best_entry["name"],
        "best_model_key": best_entry["key"],
        "selected_resnet18_variant": resnet18_variant,
        "selected_resnet18_checkpoint": resnet18_ckpt.relative_to(PROJECT_ROOT).as_posix(),
        "models": {
            entry["key"]: {
                "name": entry["name"],
                "checkpoint": entry["checkpoint"],
                **entry["metrics"],
            }
            for entry in results
        },
    }
    OUTPUT_METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_METRICS_JSON.open("w", encoding="utf-8") as out_file:
        json.dump(report_payload, out_file, indent=2, ensure_ascii=False)

    # Legjobb modell rekord-szintű predikciói CSV-ben
    _save_best_predictions_csv(
        test_record_ids,
        best_entry["y_true"],
        best_entry["y_probs"],
        OUTPUT_PREDICTIONS_CSV,
    )

    # Kiértékelő ábrák mentése
    comparison_rows = [
        {
            "name": entry["chart_name"],
            "accuracy": float(entry["metrics"]["accuracy"]),
            "macro_f1": float(entry["metrics"]["macro_f1"]),
        }
        for entry in results
    ]
    plot_test_model_comparison(comparison_rows, COMPARISON_PLOT_PATH, target_accuracy=0.80)
    plot_confusion_matrix(
        best_entry["metrics"]["confusion_matrix"],
        CM_BEST_PLOT_PATH,
        title=f"Konfúziós mátrix – {best_entry['name']} (teszt)",
    )
    plot_roc_curves(
        best_entry["y_true"],
        best_entry["y_probs"],
        ROC_BEST_PLOT_PATH,
        title=f"OvR ROC-görbék – {best_entry['name']} (teszt)",
    )
    plot_confusion_matrix(
        resnet18_entry["metrics"]["confusion_matrix"],
        CM_RESNET18_PLOT_PATH,
        title=f"Konfúziós mátrix – {resnet18_entry['name']} (teszt)",
    )

    print(f"\nMetrikák:    {OUTPUT_METRICS_JSON}")
    print(f"Predikciók:  {OUTPUT_PREDICTIONS_CSV}")
    print(
        f"Ábrák:       {COMPARISON_PLOT_PATH}, {CM_BEST_PLOT_PATH}, "
        f"{ROC_BEST_PLOT_PATH}, {CM_RESNET18_PLOT_PATH}"
    )


if __name__ == "__main__":
    main()
