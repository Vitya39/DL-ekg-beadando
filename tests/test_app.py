"""Füsttesztek a Streamlit webes felülethez (`app.py`) és a segédfüggvényeihez."""

import ast
import py_compile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"


def _sample_mock_results() -> dict[str, dict[str, object]]:
    """Valósághű, determinisztikus mock predikciós szótár GPU nélküli tesztekhez."""
    return {
        "1D ResNet + BiGRU": {
            "pred_label": "N",
            "confidence": 0.912,
            "probs": {"N": 0.912, "O": 0.058, "A": 0.021, "~": 0.009},
        },
        "2D Spectrogram ResNet18": {
            "pred_label": "N",
            "confidence": 0.845,
            "probs": {"N": 0.845, "O": 0.110, "A": 0.035, "~": 0.010},
        },
        "Baseline (RandomForest)": {
            "pred_label": "O",
            "confidence": 0.520,
            "probs": {"N": 0.340, "O": 0.520, "A": 0.100, "~": 0.040},
        },
        "Simple 1D CNN": {
            "pred_label": "N",
            "confidence": 0.780,
            "probs": {"N": 0.780, "O": 0.150, "A": 0.050, "~": 0.020},
        },
    }


def test_app_compiles_cleanly() -> None:
    """Az `app.py` szintaktikailag érvényes Python 3.13 kód és lefordul hiba nélkül."""
    assert APP_PATH.is_file()
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    assert isinstance(tree, ast.Module)
    py_compile.compile(str(APP_PATH), doraise=True)


def test_format_apple_label() -> None:
    """Az Apple Watch címkeformázó helyesen kezeli a teljes és részleges értékeket."""
    assert app.format_apple_label("Szinuszritmus", "N") == "Szinuszritmus (N)"
    assert app.format_apple_label("Egyéb", None) == "Egyéb"
    assert app.format_apple_label(None, "A") == "Pitvarfibrilláció (A)"
    assert app.format_apple_label(None, None) == "Nincs címke"


def test_load_test_split_records_filters_only_test(tmp_path: Path) -> None:
    """Csak a `test` sorokat adja vissza `record_id` szerint rendezve, hiányzó fájlnál üreset."""
    splits_csv = tmp_path / "splits.csv"
    pd.DataFrame(
        [
            {"record_id": "A00010", "label": "N", "split": "train"},
            {"record_id": "A00020", "label": "A", "split": "test"},
            {"record_id": "A00005", "label": "O", "split": "test"},
            {"record_id": "A00030", "label": "~", "split": "val"},
        ]
    ).to_csv(splits_csv, index=False)

    test_df = app.load_test_split_records(splits_csv)
    assert list(test_df.columns) == ["record_id", "label"]
    assert test_df["record_id"].tolist() == ["A00005", "A00020"]
    assert test_df["label"].tolist() == ["O", "A"]

    empty_df = app.load_test_split_records(tmp_path / "missing.csv")
    assert empty_df.empty
    assert list(empty_df.columns) == ["record_id", "label"]


def test_load_physionet_test_input_real_record() -> None:
    """Valós `test` halmazos rekord betöltése élő kiértékeléshez (`EcgInput`)."""
    test_df = app.load_test_split_records()
    assert not test_df.empty
    first_id = str(test_df.loc[0, "record_id"])
    first_label = str(test_df.loc[0, "label"])

    ecg_input = app.load_physionet_test_input(first_id, first_label)
    assert ecg_input.name == first_id
    assert ecg_input.signal.ndim == 1
    assert ecg_input.signal.dtype == np.float32
    assert ecg_input.fs == 300.0
    assert ecg_input.unit == "mV"
    assert ecg_input.label_metric_title == "Valódi címke (test)"
    assert first_label in ecg_input.reference_label


def test_build_prediction_dataframe() -> None:
    """A predikciós táblázat pontosan tartalmazza a 4 osztály százalékos valószínűségeit."""
    results = _sample_mock_results()
    df = app.build_prediction_dataframe(results)

    expected_cols = [
        "Modell",
        "Predikció",
        "Konfidencia (%)",
        "N (%)",
        "O (%)",
        "A (%)",
        "~ (%)",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 4
    assert df.loc[0, "Modell"] == "1D ResNet + BiGRU"
    assert df.loc[0, "Predikció"] == "Normál (N)"
    assert np.isclose(float(df.loc[0, "Konfidencia (%)"]), 91.2, atol=1e-2)
    assert np.isclose(float(df.loc[0, "N (%)"]), 91.2, atol=1e-2)
    assert df.loc[2, "Predikció"] == "Egyéb ritmus (O)"


def test_build_probability_chart() -> None:
    """A valószínűségi sávdiagram érvényes Matplotlib Figure-t ad vissza."""
    results = _sample_mock_results()
    fig = app.build_probability_chart(results)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        tick_labels = [tick.get_text() for tick in ax.get_yticklabels()]
        assert tick_labels == list(results.keys())
    finally:
        plt.close(fig)


def test_build_ecg_figure() -> None:
    """Az EKG-hullámforma ábra legfeljebb `max_sec` másodpercet rajzol ki."""
    fs = 300.0
    t = np.arange(int(30 * fs), dtype=np.float32) / fs
    signal = np.sin(2.0 * np.pi * 1.2 * t).astype(np.float32)

    fig = app.build_ecg_figure(
        signal=signal,
        fs=fs,
        title="Teszt EKG",
        ylabel="Amplitúdó",
        max_sec=10.0,
    )
    try:
        assert isinstance(fig, Figure)
        ax = fig.axes[0]
        assert len(ax.lines) == 1
        x_data = ax.lines[0].get_xdata()
        assert len(x_data) == 3000
        assert float(x_data[-1]) <= 10.0
    finally:
        plt.close(fig)


def test_build_gradcam_figures() -> None:
    """Az 1D és 2D Grad-CAM ábrák érvényes Matplotlib Figure-t adnak vissza."""
    window = np.sin(np.linspace(0.0, 20.0, 2700, dtype=np.float32))
    cam_1d = np.linspace(0.0, 1.0, 2700, dtype=np.float32)
    fig_1d = app.build_gradcam_1d_figure(
        window_signal=window,
        cam_1d=cam_1d,
        fs=300.0,
        pred_label="N",
        confidence=0.92,
    )
    try:
        assert isinstance(fig_1d, Figure)
        assert "1D Grad-CAM" in fig_1d.axes[0].get_title()
    finally:
        plt.close(fig_1d)

    spec_2d = np.zeros((128, 128), dtype=np.float32)
    cam_2d = np.ones((128, 128), dtype=np.float32) * 0.5
    fig_2d = app.build_gradcam_2d_figure(
        spec_2d=spec_2d,
        cam_2d=cam_2d,
        duration_sec=9.0,
        pred_label="A",
        confidence=0.88,
    )
    try:
        assert isinstance(fig_2d, Figure)
        assert "2D Grad-CAM" in fig_2d.axes[0].get_title()
    finally:
        plt.close(fig_2d)
