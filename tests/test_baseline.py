"""Egységtesztek a klasszikus ML baseline moduljaihoz és a közös metrikákhoz."""

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from ecg_project.evaluation.metrics import (
    compute_classification_metrics,
    format_metrics_report,
)
from ecg_project.features.ecg_features import FEATURE_NAMES, extract_ecg_features
from ecg_project.models.baseline import build_baseline_pipeline


def test_compute_classification_metrics_perfect() -> None:
    """Hibátlan predikciókra 1.0 pontosságot, 1.0 Macro F1-et és diagonális CM-et ad."""
    y_true = [0, 1, 2, 3, 0, 1]
    y_pred = [0, 1, 2, 3, 0, 1]

    metrics = compute_classification_metrics(y_true, y_pred)

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == [
        [2, 0, 0, 0],
        [0, 2, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    per_class = metrics["per_class"]
    assert isinstance(per_class, dict)
    assert list(per_class.keys()) == ["N", "O", "A", "~"]
    assert per_class["N"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2}
    assert per_class["~"]["support"] == 1


def test_compute_classification_metrics_missing_class_zero_division() -> None:
    """Hiányzó osztály esetén sem dob hibát, és 4x4-es konfúziós mátrixot ad vissza."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    metrics = compute_classification_metrics(y_true, y_pred)

    assert metrics["accuracy"] == pytest.approx(0.75)
    cm = metrics["confusion_matrix"]
    assert isinstance(cm, list)
    assert len(cm) == 4
    assert all(len(row) == 4 for row in cm)
    per_class = metrics["per_class"]
    assert isinstance(per_class, dict)
    assert per_class["A"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    assert per_class["~"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}


def test_compute_classification_metrics_invalid_inputs() -> None:
    """Üres vagy eltérő hosszúságú bemenetre ValueError-t dob."""
    with pytest.raises(ValueError):
        compute_classification_metrics([], [])
    with pytest.raises(ValueError):
        compute_classification_metrics([0, 1], [0])


def test_format_metrics_report_contains_expected_sections() -> None:
    """A formázott riport tartalmazza az Accuracy, Macro F1 és az összes osztály nevét."""
    metrics = compute_classification_metrics([0, 1, 2, 3], [0, 1, 0, 3])
    report = format_metrics_report(metrics)

    lines = report.splitlines()
    assert len(lines) == 6
    assert "Accuracy: 75.00%" in report
    assert "Macro F1:" in report
    for label in ("N", "O", "A", "~"):
        assert label in report


def test_extract_ecg_features_peaky_signal() -> None:
    """Periodikus csúcsokat tartalmazó szintetikus jelből helyes alakú és ritmusú jellemzőket nyer."""
    fs = 300.0
    t = np.arange(0, 10.0, 1.0 / fs, dtype=np.float32)
    # 1 Hz-es szinusz + éles QRS-szerű impulzusok másodpercenként
    signal = 0.2 * np.sin(2.0 * np.pi * 1.0 * t)
    for sec in range(1, 10):
        center = int(sec * fs)
        signal[center - 2 : center + 3] += np.array([1.0, 3.0, 6.0, 3.0, 1.0], dtype=np.float32)

    features = extract_ecg_features(signal, fs=fs)

    assert features.shape == (len(FEATURE_NAMES),)
    assert features.dtype == np.float32
    assert np.all(np.isfinite(features))

    feat_map = dict(zip(FEATURE_NAMES, features, strict=True))
    assert feat_map["peak_rate_hz"] == pytest.approx(0.9, abs=0.15)
    assert feat_map["rr_mean"] == pytest.approx(1.0, abs=0.05)
    assert feat_map["rr_std"] < 0.05
    assert feat_map["rmssd"] < 0.05

    # Polaritás-megfordításra a ritmusjellemzők változatlanok maradnak
    inverted_features = extract_ecg_features(-signal, fs=fs)
    inv_map = dict(zip(FEATURE_NAMES, inverted_features, strict=True))
    assert inv_map["peak_rate_hz"] == pytest.approx(feat_map["peak_rate_hz"])
    assert inv_map["rr_mean"] == pytest.approx(feat_map["rr_mean"])


@pytest.mark.parametrize("constant_value", [0.0, 2.5])
def test_extract_ecg_features_flat_signal(constant_value: float) -> None:
    """Lapos (konstans) jelre nem ad NaN/Inf értéket, és az RR jellemzők 0.0-k."""
    signal = np.full(1500, constant_value, dtype=np.float32)
    features = extract_ecg_features(signal, fs=300.0)

    assert features.shape == (len(FEATURE_NAMES),)
    assert features.dtype == np.float32
    assert np.all(np.isfinite(features))

    feat_map = dict(zip(FEATURE_NAMES, features, strict=True))
    zero_features = (
        "std",
        "iqr",
        "zero_crossing_rate",
        "peak_rate_hz",
        "rr_mean",
        "rr_std",
        "rr_cv",
        "rr_min",
        "rr_max",
        "rmssd",
    )
    for name in zero_features:
        assert feat_map[name] == pytest.approx(0.0)


def test_extract_ecg_features_invalid_inputs() -> None:
    """Üres, nem 1D jelre vagy nem pozitív fs-re ValueError-t dob."""
    with pytest.raises(ValueError):
        extract_ecg_features(np.array([], dtype=np.float32))
    with pytest.raises(ValueError):
        extract_ecg_features(np.zeros((2, 10), dtype=np.float32))
    with pytest.raises(ValueError):
        extract_ecg_features(np.zeros(100, dtype=np.float32), fs=0.0)


def test_build_baseline_pipeline_fit_predict_smoke() -> None:
    """A baseline pipeline képes tanulni és predikálni egy kis szintetikus 4 osztályos adaton."""
    rng = np.random.default_rng(42)
    n_per_class = 12
    x_parts = []
    y_parts = []
    for cls_idx in range(4):
        samples = rng.normal(
            loc=cls_idx * 3.0,
            scale=0.5,
            size=(n_per_class, len(FEATURE_NAMES)),
        )
        x_parts.append(samples)
        y_parts.append(np.full(n_per_class, cls_idx, dtype=np.int64))

    x_train = np.vstack(x_parts).astype(np.float32)
    y_train = np.concatenate(y_parts)

    pipeline = build_baseline_pipeline(seed=42)
    assert isinstance(pipeline, Pipeline)
    assert "scaler" in pipeline.named_steps
    assert "clf" in pipeline.named_steps

    pipeline.fit(x_train, y_train)
    preds = pipeline.predict(x_train)

    assert preds.shape == y_train.shape
    assert set(np.unique(preds)).issubset({0, 1, 2, 3})
    assert np.mean(preds == y_train) >= 0.9
