"""Offline egységtesztek a végső teszthalmaz-kiértékelő modulhoz (`test_eval.py`)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ecg_project.evaluation.metrics import CLASS_LABELS
from ecg_project.evaluation.test_eval import (
    compute_roc_auc,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_test_model_comparison,
    predict_sliding_windows_probs,
)


class _DummySignalModel(nn.Module):
    """Apró determinisztikus modell: [B, 1, L] -> [B, 4] logitok."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.head = nn.Linear(1, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.mean(dim=-1))


def test_predict_sliding_windows_probs_shapes_and_probabilities() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    records = [
        (rng.normal(size=900).astype(np.float32), idx % 4)
        for idx in range(6)
    ]
    model = _DummySignalModel(num_classes=4)

    y_true, y_probs = predict_sliding_windows_probs(
        model,
        records,
        window_samples=300,
        stride_samples=150,
        device=torch.device("cpu"),
    )

    assert y_true.shape == (6,)
    assert y_true.dtype == np.int64
    assert y_probs.shape == (6, 4)
    assert y_probs.dtype == np.float32
    assert np.all(y_probs >= 0.0) and np.all(y_probs <= 1.0)
    assert np.allclose(y_probs.sum(axis=1), 1.0, atol=1e-5)
    assert y_true.tolist() == [0, 1, 2, 3, 0, 1]


def test_predict_sliding_windows_probs_invalid_inputs_raise() -> None:
    model = _DummySignalModel()
    dummy_records = [(np.zeros(500, dtype=np.float32), 0)]
    device = torch.device("cpu")

    with pytest.raises(ValueError):
        predict_sliding_windows_probs(model, [], 300, 150, device)
    with pytest.raises(ValueError):
        predict_sliding_windows_probs(model, dummy_records, 0, 150, device)
    with pytest.raises(ValueError):
        predict_sliding_windows_probs(model, dummy_records, 300, 0, device)


def test_compute_roc_auc_perfect_and_imperfect_predictions() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    perfect_probs = np.eye(4, dtype=np.float32)[y_true]

    perfect = compute_roc_auc(y_true, perfect_probs)
    assert set(perfect.keys()) == {"macro_roc_auc", "per_class_roc_auc"}
    assert float(perfect["macro_roc_auc"]) == pytest.approx(1.0)
    per_class = perfect["per_class_roc_auc"]
    assert isinstance(per_class, dict)
    assert list(per_class.keys()) == CLASS_LABELS
    assert all(float(per_class[label]) == pytest.approx(1.0) for label in CLASS_LABELS)

    rng = np.random.default_rng(7)
    imperfect_probs = rng.dirichlet(np.ones(4), size=len(y_true)).astype(np.float32)
    imperfect = compute_roc_auc(y_true, imperfect_probs)
    macro_val = float(imperfect["macro_roc_auc"])
    assert 0.0 <= macro_val <= 1.0
    imperfect_per_class = imperfect["per_class_roc_auc"]
    assert isinstance(imperfect_per_class, dict)
    for label in CLASS_LABELS:
        assert 0.0 <= float(imperfect_per_class[label]) <= 1.0


def test_compute_roc_auc_missing_class_and_shape_validation() -> None:
    # A 3-as ("~") osztály hiányzik ebből a kis szintetikus kötegből
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_probs = np.array(
        [
            [0.85, 0.05, 0.05, 0.05],
            [0.80, 0.10, 0.05, 0.05],
            [0.10, 0.80, 0.05, 0.05],
            [0.05, 0.85, 0.05, 0.05],
            [0.05, 0.10, 0.80, 0.05],
            [0.05, 0.05, 0.85, 0.05],
        ],
        dtype=np.float32,
    )

    result = compute_roc_auc(y_true, y_probs)
    per_class = result["per_class_roc_auc"]
    assert isinstance(per_class, dict)
    assert np.isnan(float(per_class["~"]))
    assert float(per_class["N"]) == pytest.approx(1.0)
    assert float(result["macro_roc_auc"]) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        compute_roc_auc(y_true, y_probs[:, :3])


def test_evaluation_plots_create_non_empty_pngs(tmp_path: Path) -> None:
    cm = [
        [80, 8, 2, 1],
        [10, 45, 4, 2],
        [2, 5, 22, 1],
        [1, 3, 0, 9],
    ]
    cm_path = plot_confusion_matrix(cm, tmp_path / "cm.png", title="Teszt konfúziós mátrix")

    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
    rng = np.random.default_rng(42)
    logits = np.eye(4)[y_true] * 2.5 + rng.normal(scale=0.5, size=(len(y_true), 4))
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    y_probs = (exp_logits / exp_logits.sum(axis=1, keepdims=True)).astype(np.float32)
    roc_path = plot_roc_curves(y_true, y_probs, tmp_path / "roc.png", title="Teszt ROC")

    model_results = [
        {"name": "Baseline\n(RF)", "accuracy": 0.69, "macro_f1": 0.58},
        {"name": "1D CNN", "accuracy": 0.62, "macro_f1": 0.57},
        {"name": "1D ResNet\n+ BiGRU", "accuracy": 0.85, "macro_f1": 0.78},
        {"name": "2D Spec\nResNet18", "accuracy": 0.83, "macro_f1": 0.76},
    ]
    cmp_path = plot_test_model_comparison(model_results, tmp_path / "cmp.png", target_accuracy=0.80)

    for path in (cm_path, roc_path, cmp_path):
        assert path.is_file()
        data = path.read_bytes()
        assert len(data) > 0
        assert data.startswith(b"\x89PNG")


def test_plot_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        plot_confusion_matrix([[1, 2], [3, 4]], tmp_path / "bad_cm.png", title="Bad")
    with pytest.raises(ValueError):
        plot_test_model_comparison([], tmp_path / "bad_cmp.png")
