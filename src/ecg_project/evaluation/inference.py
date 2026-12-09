"""Közös többmodelles EKG-inferencia (CLI és webes felület számára)."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from ecg_project.data.physionet import IDX_TO_LABEL, LABEL_TO_IDX, load_physionet_record
from ecg_project.evaluation.metrics import CLASS_INDICES, CLASS_LABELS
from ecg_project.features.ecg_features import extract_ecg_features
from ecg_project.models.baseline import build_baseline_pipeline
from ecg_project.models.cnn1d import SimpleEcgCNN
from ecg_project.models.resnet_bigru import ResNetBiGRU
from ecg_project.models.spectrogram_resnet import SpectrogramResNet18
from ecg_project.preprocessing.signal import extract_sliding_windows, preprocess_signal

MODEL_ORDER: list[str] = [
    "1D ResNet + BiGRU",
    "2D Spectrogram ResNet18",
    "Baseline (RandomForest)",
    "Simple 1D CNN",
]


def _preprocess_from_cfg(signal: np.ndarray, orig_fs: float, preprocess_cfg: dict) -> np.ndarray:
    """Előfeldolgoz egy 1D EKG-jelet a konfigurációs szótár paramétereivel."""
    sig_cfg = preprocess_cfg.get("signal", preprocess_cfg)
    clip_raw = sig_cfg.get("clip_value", 10.0)
    return preprocess_signal(
        signal,
        orig_fs=orig_fs,
        target_fs=float(sig_cfg.get("target_fs", 300.0)),
        lowcut=float(sig_cfg.get("bandpass_low_hz", 0.5)),
        highcut=float(sig_cfg.get("bandpass_high_hz", 40.0)),
        filter_order=int(sig_cfg.get("filter_order", 4)),
        norm_method=str(sig_cfg.get("norm_method", "robust")),  # type: ignore[arg-type]
        norm_eps=float(sig_cfg.get("norm_eps", 1e-6)),
        clip_value=float(clip_raw) if clip_raw is not None else None,
    )


def ensure_baseline_checkpoint(
    checkpoint_path: Path,
    splits_csv: Path,
    raw_dir: Path,
    preprocess_cfg: dict,
) -> Path:
    """Visszaadja a mentett RandomForest checkpointot; ha hiányzik, betanítja és elmenti.

    Args:
        checkpoint_path: A `baseline_rf.joblib` célútvonala.
        splits_csv: A felosztásokat tartalmazó `splits.csv` útvonala.
        raw_dir: A PhysioNet 2017 WFDB fájlok könyvtára.
        preprocess_cfg: Az előfeldolgozási konfiguráció.

    Returns:
        A létező vagy frissen mentett `.joblib` checkpoint útvonala.
    """
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.is_file():
        return ckpt_path

    splits_df = pd.read_csv(splits_csv)
    train_df = splits_df.loc[splits_df["split"] == "train"]
    sig_cfg = preprocess_cfg.get("signal", preprocess_cfg)
    target_fs = float(sig_cfg.get("target_fs", 300.0))

    features: list[np.ndarray] = []
    labels: list[int] = []
    for record_id, label in zip(
        train_df["record_id"].astype(str),
        train_df["label"].astype(str),
        strict=True,
    ):
        raw_signal, orig_fs = load_physionet_record(Path(raw_dir) / record_id)
        processed = _preprocess_from_cfg(raw_signal, orig_fs=orig_fs, preprocess_cfg=preprocess_cfg)
        features.append(extract_ecg_features(processed, fs=target_fs))
        labels.append(LABEL_TO_IDX[label])

    x_train = np.vstack(features).astype(np.float32)
    y_train = np.asarray(labels, dtype=np.int64)

    pipeline = build_baseline_pipeline(seed=int(preprocess_cfg.get("seed", 42)))
    pipeline.fit(x_train, y_train)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ckpt_path)
    return ckpt_path


def load_all_models(
    device: torch.device,
    project_root: Path | None = None,
) -> dict[str, object]:
    """Betölti mind a 4 tanított EKG-modellt `MODEL_ORDER` sorrendben.

    Args:
        device: PyTorch futtatási eszköz (`cpu` vagy `cuda`).
        project_root: A projekt gyökérkönyvtára (`None` esetén automatikusan felismert).

    Returns:
        Szótár `MODEL_ORDER` kulcsokkal és kiértékelési (`eval`) módú modellekkel.
    """
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
    checkpoints_dir = root / "checkpoints"

    preprocess_cfg_path = root / "configs" / "preprocessing.yaml"
    with preprocess_cfg_path.open("r", encoding="utf-8") as handle:
        preprocess_cfg = yaml.safe_load(handle)

    resnet_bigru = ResNetBiGRU().to(device)
    resnet_bigru.load_state_dict(
        torch.load(checkpoints_dir / "resnet_bigru_best.pt", map_location=device, weights_only=True)
    )
    resnet_bigru.eval()

    spec_resnet18 = SpectrogramResNet18(pretrained=False).to(device)
    spec_resnet18.load_state_dict(
        torch.load(
            checkpoints_dir / "spectrogram_resnet18_ft_best.pt",
            map_location=device,
            weights_only=True,
        )
    )
    spec_resnet18.eval()

    baseline_path = ensure_baseline_checkpoint(
        checkpoint_path=checkpoints_dir / "baseline_rf.joblib",
        splits_csv=root / "data" / "processed" / "splits.csv",
        raw_dir=root / "data" / "raw" / "training2017",
        preprocess_cfg=preprocess_cfg,
    )
    baseline_rf = joblib.load(baseline_path)

    cnn1d = SimpleEcgCNN().to(device)
    cnn1d.load_state_dict(
        torch.load(checkpoints_dir / "cnn1d_best.pt", map_location=device, weights_only=True)
    )
    cnn1d.eval()

    loaded: dict[str, object] = {
        "1D ResNet + BiGRU": resnet_bigru,
        "2D Spectrogram ResNet18": spec_resnet18,
        "Baseline (RandomForest)": baseline_rf,
        "Simple 1D CNN": cnn1d,
    }
    return {name: loaded[name] for name in MODEL_ORDER}


def _align_sklearn_probs(model: object, raw_probs: np.ndarray) -> np.ndarray:
    """A scikit-learn `predict_proba` kimenetét a `[0, 1, 2, 3]` (`N, O, A, ~`) sorrendbe rendezi."""
    probs_1d = np.asarray(raw_probs, dtype=np.float64).ravel()
    classes = list(getattr(model, "classes_", CLASS_INDICES))
    if classes == CLASS_INDICES and probs_1d.size == len(CLASS_INDICES):
        return probs_1d

    aligned = np.zeros(len(CLASS_INDICES), dtype=np.float64)
    for col_idx, cls_idx in enumerate(classes):
        idx = int(cls_idx)
        if idx in IDX_TO_LABEL:
            aligned[idx] = float(probs_1d[col_idx])
    return aligned


def predict_signal_all_models(
    signal: np.ndarray,
    orig_fs: float,
    models: dict[str, object],
    preprocess_cfg: dict,
    device: torch.device,
    selected_models: list[str] | None = None,
) -> tuple[np.ndarray, dict[str, dict[str, object]]]:
    """Egyszer előfeldolgoz egy 1D EKG-jelet, majd prediktál a kiválasztott modellekkel.

    Args:
        signal: Nyers 1D EKG-jel.
        orig_fs: A bemeneti jel mintavételezési frekvenciája (Hz).
        models: Betöltött modellek szótára (`load_all_models` kimenete).
        preprocess_cfg: Az előfeldolgozási és ablakozási konfiguráció.
        device: PyTorch futtatási eszköz.
        selected_models: Opcionális szűkített modellnév-lista (`None` esetén az összes modell).

    Returns:
        `(processed_signal, results)` pár, ahol minden modellhez
        `{"pred_label": str, "confidence": float, "probs": {"N", "O", "A", "~"}}` tartozik.
    """
    sig_cfg = preprocess_cfg.get("signal", preprocess_cfg)
    win_cfg = preprocess_cfg.get("windowing", {})
    target_fs = float(sig_cfg.get("target_fs", 300.0))
    window_samples = round(float(win_cfg.get("window_sec", 9.0)) * target_fs)
    stride_samples = round(float(win_cfg.get("eval_stride_sec", 4.5)) * target_fs)

    processed = _preprocess_from_cfg(signal, orig_fs=orig_fs, preprocess_cfg=preprocess_cfg)

    model_names = list(models.keys()) if selected_models is None else selected_models
    window_batch: torch.Tensor | None = None
    rf_features: np.ndarray | None = None
    results: dict[str, dict[str, object]] = {}

    for name in model_names:
        model = models[name]
        if isinstance(model, nn.Module):
            if window_batch is None:
                windows = extract_sliding_windows(
                    processed,
                    window_samples=window_samples,
                    stride_samples=stride_samples,
                )
                window_batch = torch.from_numpy(windows[:, None, :].copy()).to(
                    device=device,
                    dtype=torch.float32,
                )
            model.eval()
            with torch.no_grad():
                probs_vec = torch.softmax(model(window_batch), dim=1).mean(dim=0).cpu().numpy()
        else:
            if rf_features is None:
                rf_features = extract_ecg_features(processed, fs=target_fs)[np.newaxis, :]
            raw_probs = model.predict_proba(rf_features)[0]  # type: ignore[attr-defined]
            probs_vec = _align_sklearn_probs(model, raw_probs)

        probs_dict = {
            label: float(probs_vec[idx])
            for idx, label in zip(CLASS_INDICES, CLASS_LABELS, strict=True)
        }
        pred_idx = int(np.argmax(probs_vec))
        results[name] = {
            "pred_label": IDX_TO_LABEL[pred_idx],
            "confidence": float(probs_vec[pred_idx]),
            "probs": probs_dict,
        }

    return processed, results
