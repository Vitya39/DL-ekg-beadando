"""Osztályozási metrikák és riportformázás az EKG ritmusosztályozáshoz."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from ecg_project.data.physionet import IDX_TO_LABEL, LABEL_TO_IDX

CLASS_LABELS: list[str] = ["N", "O", "A", "~"]
CLASS_INDICES: list[int] = [LABEL_TO_IDX[label] for label in CLASS_LABELS]


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> dict[str, object]:
    """Kiszámítja az alapvető többosztályos metrikákat a 4 EKG osztályra.

    Args:
        y_true: Valódi osztályindexek (`0="N", 1="O", 2="A", 3="~"`).
        y_pred: Prediktált osztályindexek.

    Returns:
        Szótár az alábbi kulcsokkal:
        - `"accuracy"`: `float`
        - `"macro_f1"`: `float`
        - `"per_class"`: osztályonkénti `precision`, `recall`, `f1`, `support`
        - `"confusion_matrix"`: 4x4-es `list[list[int]]` a `[0, 1, 2, 3]` sorrendben.

    Raises:
        ValueError: Ha a bemenetek üresek vagy eltérő hosszúságúak.
    """
    true_arr = np.asarray(y_true, dtype=int).ravel()
    pred_arr = np.asarray(y_pred, dtype=int).ravel()
    if true_arr.size == 0 or pred_arr.size == 0:
        raise ValueError("A y_true és y_pred tömbök nem lehetnek üresek.")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Eltérő elemszám: y_true={true_arr.shape[0]}, y_pred={pred_arr.shape[0]}."
        )

    accuracy = float(accuracy_score(true_arr, pred_arr))
    macro_f1 = float(
        f1_score(true_arr, pred_arr, labels=CLASS_INDICES, average="macro", zero_division=0)
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        true_arr,
        pred_arr,
        labels=CLASS_INDICES,
        zero_division=0,
    )
    cm = confusion_matrix(true_arr, pred_arr, labels=CLASS_INDICES)

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, prec, rec, f1_val, sup in zip(
        CLASS_INDICES, precision, recall, f1, support, strict=True
    ):
        label = IDX_TO_LABEL[idx]
        per_class[label] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1_val),
            "support": int(sup),
        }

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def format_metrics_report(metrics: dict[str, object]) -> str:
    """Tömör, ember által olvasható többosztályos kiértékelési jelentést készít.

    Args:
        metrics: A `compute_classification_metrics` által visszaadott szótár.

    Returns:
        Többsoros szöveges összefoglaló Accuracy, Macro F1 és osztályonkénti értékekkel.
    """
    accuracy = float(metrics["accuracy"])
    macro_f1 = float(metrics["macro_f1"])
    per_class = metrics["per_class"]
    assert isinstance(per_class, dict)

    lines = [
        f"Accuracy: {accuracy * 100:.2f}% | Macro F1: {macro_f1:.4f}",
        f"{'Class':<6} {'Precision':>9} {'Recall':>9} {'F1':>9} {'Support':>8}",
    ]
    for label in CLASS_LABELS:
        cls_stats = per_class[label]
        lines.append(
            f"{label:<6} "
            f"{float(cls_stats['precision']):>9.4f} "
            f"{float(cls_stats['recall']):>9.4f} "
            f"{float(cls_stats['f1']):>9.4f} "
            f"{int(cls_stats['support']):>8d}"
        )
    return "\n".join(lines)
