"""Offline egységtesztek a hibaelemzéshez és az 1D/2D Grad-CAM modulhoz."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ecg_project.evaluation import error_analysis
from ecg_project.evaluation.error_analysis import (
    DURATION_BUCKETS,
    analyze_errors_by_duration,
    find_high_confidence_errors,
    plot_error_rate_by_duration,
    plot_high_confidence_errors,
    summarize_confusion_pairs,
)
from ecg_project.explainability.gradcam import (
    compute_gradcam_1d,
    compute_gradcam_2d,
    plot_gradcam_1d_examples,
    plot_gradcam_2d_examples,
)
from ecg_project.models.resnet_bigru import ResNetBiGRU
from ecg_project.models.spectrogram_resnet import SpectrogramResNet18


def _sample_predictions_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "record_id": "R001",
                "true_label": "N",
                "pred_label": "N",
                "prob_N": 0.92,
                "prob_O": 0.05,
                "prob_A": 0.02,
                "prob_noisy": 0.01,
                "correct": True,
            },
            {
                "record_id": "R002",
                "true_label": "O",
                "pred_label": "N",
                "prob_N": 0.88,
                "prob_O": 0.08,
                "prob_A": 0.02,
                "prob_noisy": 0.02,
                "correct": False,
            },
            {
                "record_id": "R003",
                "true_label": "O",
                "pred_label": "N",
                "prob_N": 0.65,
                "prob_O": 0.25,
                "prob_A": 0.05,
                "prob_noisy": 0.05,
                "correct": False,
            },
            {
                "record_id": "R004",
                "true_label": "A",
                "pred_label": "O",
                "prob_N": 0.03,
                "prob_O": 0.91,
                "prob_A": 0.04,
                "prob_noisy": 0.02,
                "correct": False,
            },
        ]
    )


def test_summarize_confusion_pairs_counts_and_order() -> None:
    df = _sample_predictions_df()
    result = summarize_confusion_pairs(df)

    assert list(result.columns) == ["true_label", "pred_label", "count", "share_of_errors_pct"]
    assert len(result) == 2
    assert result.iloc[0]["true_label"] == "O"
    assert result.iloc[0]["pred_label"] == "N"
    assert int(result.iloc[0]["count"]) == 2
    assert pytest.approx(float(result["share_of_errors_pct"].sum()), rel=1e-6) == 100.0


def test_summarize_confusion_pairs_no_errors() -> None:
    df = _sample_predictions_df().iloc[[0]].copy()
    result = summarize_confusion_pairs(df)
    assert result.empty
    assert list(result.columns) == ["true_label", "pred_label", "count", "share_of_errors_pct"]


def test_find_high_confidence_errors_filters_and_sorts() -> None:
    df = _sample_predictions_df()
    result = find_high_confidence_errors(df, min_confidence=0.80, top_k=5)

    assert list(result["record_id"]) == ["R004", "R002"]
    assert pytest.approx(float(result.iloc[0]["confidence"]), rel=1e-6) == 0.91
    assert pytest.approx(float(result.iloc[1]["confidence"]), rel=1e-6) == 0.88

    top1 = find_high_confidence_errors(df, min_confidence=0.80, top_k=1)
    assert list(top1["record_id"]) == ["R004"]


def test_analyze_errors_by_duration_buckets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    df = _sample_predictions_df()
    durations = {"R001": 10.0, "R002": 30.0, "R003": 30.0, "R004": 55.0}

    def _fake_duration(record_path: Path) -> float:
        return durations[record_path.name]

    monkeypatch.setattr(error_analysis, "_get_record_duration_sec", _fake_duration)
    result = analyze_errors_by_duration(df, tmp_path)

    assert list(result["bucket"]) == list(DURATION_BUCKETS)
    by_bucket = result.set_index("bucket")
    assert int(by_bucket.loc["<15s", "count"]) == 1
    assert pytest.approx(float(by_bucket.loc["<15s", "accuracy"])) == 1.0
    assert int(by_bucket.loc["15-35s", "count"]) == 2
    assert pytest.approx(float(by_bucket.loc["15-35s", "error_rate_pct"])) == 100.0
    assert int(by_bucket.loc["35-45s", "count"]) == 0
    assert int(by_bucket.loc[">45s", "count"]) == 1


def test_compute_gradcam_1d_resnet_bigru() -> None:
    torch.manual_seed(0)
    model = ResNetBiGRU(num_classes=4, gru_hidden=16, gru_layers=1, dropout=0.1)
    signal = torch.randn(1, 1, 600)

    cam, class_idx, confidence = compute_gradcam_1d(model, model.encoder[-1], signal)

    assert cam.shape == (600,)
    assert cam.dtype == np.float32
    assert np.all(np.isfinite(cam))
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0
    assert 0 <= class_idx < 4
    assert 0.0 <= confidence <= 1.0
    assert len(model.encoder[-1]._forward_hooks) == 0
    assert len(model.encoder[-1]._backward_hooks) == 0

    cam_cls, fixed_idx, _ = compute_gradcam_1d(model, model.encoder[-1], signal, target_class=2)
    assert cam_cls.shape == (600,)
    assert fixed_idx == 2


def test_compute_gradcam_2d_spectrogram_resnet18() -> None:
    torch.manual_seed(0)
    model = SpectrogramResNet18(num_classes=4, pretrained=False, image_size=(64, 64))
    signal = torch.randn(1, 1, 900)

    spec_2d, cam_2d, class_idx, confidence = compute_gradcam_2d(
        model,
        model.backbone.layer4,
        signal,
    )

    assert spec_2d.shape == (64, 64)
    assert cam_2d.shape == (64, 64)
    assert spec_2d.dtype == np.float32
    assert cam_2d.dtype == np.float32
    assert np.all(np.isfinite(spec_2d))
    assert np.all(np.isfinite(cam_2d))
    assert float(cam_2d.min()) >= 0.0
    assert float(cam_2d.max()) <= 1.0
    assert 0 <= class_idx < 4
    assert 0.0 <= confidence <= 1.0
    assert len(model.backbone.layer4._forward_hooks) == 0
    assert len(model.backbone.layer4._backward_hooks) == 0


def test_plot_generation_error_and_gradcam(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    duration_df = pd.DataFrame(
        {
            "bucket": list(DURATION_BUCKETS),
            "count": [10, 80, 15, 5],
            "accuracy": [0.7, 0.85, 0.8, 0.6],
            "error_rate_pct": [30.0, 15.0, 20.0, 40.0],
        }
    )
    dur_png = plot_error_rate_by_duration(duration_df, tmp_path / "duration.png")
    assert dur_png.is_file() and dur_png.stat().st_size > 0

    rng = np.random.default_rng(42)

    def _fake_loader(_path: Path) -> tuple[np.ndarray, float]:
        t = np.linspace(0.0, 10.0, 3000, dtype=np.float32)
        sig = np.sin(2.0 * np.pi * 1.5 * t) + 0.05 * rng.standard_normal(len(t))
        return sig.astype(np.float32), 300.0

    monkeypatch.setattr(error_analysis, "load_physionet_record", _fake_loader)
    preprocess_cfg = {
        "signal": {
            "target_fs": 300.0,
            "bandpass_low_hz": 0.5,
            "bandpass_high_hz": 40.0,
            "filter_order": 4,
            "norm_method": "robust",
            "norm_eps": 1e-6,
            "clip_value": 10.0,
        },
        "windowing": {"window_sec": 9.0, "eval_stride_sec": 4.5},
    }
    errors_df = find_high_confidence_errors(_sample_predictions_df(), min_confidence=0.80, top_k=4)
    err_png = plot_high_confidence_errors(
        errors_df,
        raw_dir=tmp_path,
        preprocess_cfg=preprocess_cfg,
        output_path=tmp_path / "errors.png",
        max_examples=2,
    )
    assert err_png.is_file() and err_png.stat().st_size > 0

    examples_1d = [
        {
            "record_id": f"R{i}",
            "true_label": lbl,
            "pred_label": lbl,
            "confidence": 0.95,
            "signal": np.sin(np.linspace(0, 20, 600)).astype(np.float32),
            "cam": np.linspace(0.0, 1.0, 600, dtype=np.float32),
        }
        for i, lbl in enumerate(("N", "O", "A", "~"))
    ]
    g1_png = plot_gradcam_1d_examples(examples_1d, tmp_path / "gradcam_1d.png", fs=300.0)
    assert g1_png.is_file() and g1_png.stat().st_size > 0

    examples_2d = [
        {
            "record_id": f"R{i}",
            "true_label": lbl,
            "pred_label": lbl,
            "confidence": 0.92,
            "spectrogram": rng.standard_normal((32, 32)).astype(np.float32),
            "cam": np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape(32, 32),
        }
        for i, lbl in enumerate(("N", "O", "A", "~"))
    ]
    g2_png = plot_gradcam_2d_examples(examples_2d, tmp_path / "gradcam_2d.png")
    assert g2_png.is_file() and g2_png.stat().st_size > 0
