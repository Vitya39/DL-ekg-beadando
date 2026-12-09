"""Egységtesztek az Apple Watch CSV-betöltőhöz és a többmodelles inferenciához."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from ecg_project.data.apple_watch import (
    AppleWatchRecord,
    load_apple_watch_csv,
    map_apple_classification,
    parse_apple_watch_csv_text,
)
from ecg_project.evaluation.inference import predict_signal_all_models
from ecg_project.evaluation.metrics import CLASS_LABELS
from ecg_project.features.ecg_features import FEATURE_NAMES


def _make_sample_rows(count: int = 120, decimal_comma: bool = True) -> str:
    rows: list[str] = []
    for idx in range(count):
        val = np.sin(2.0 * np.pi * idx / 20.0) * 15.25 - 0.5
        formatted = f"{val:.3f}".replace(".", ",") if decimal_comma else f"{val:.3f}"
        rows.append(formatted)
    return "\n".join(rows)


def test_parse_hungarian_decimal_comma_csv() -> None:
    """Magyar tizedesvesszős Apple Watch CSV pontos beolvasása."""
    csv_text = (
        "\ufeffNév,Minta Elek\n"
        "Születési dátum,1990-01-01\n"
        "Rögzítés dátuma,2026-01-15 10:20:30 +0100\n"
        "Osztályozás,Szinuszritmus\n"
        "Tünetek,\n"
        "Szoftververzió,1.90\n"
        'Eszköz,"Watch7,5"\n'
        "Mintavételezés,512 hertz\n"
        "\n"
        "Érzékelő,I. érzékelő\n"
        "Egység,µV\n"
        "\n"
        "10,948\n"
        "-0,332\n"
        + _make_sample_rows(118, decimal_comma=True)
    )
    record = parse_apple_watch_csv_text(csv_text, filename="hu_sample.csv")

    assert record.filename == "hu_sample.csv"
    assert record.fs == pytest.approx(512.0)
    assert record.unit == "µV"
    assert record.apple_classification == "Szinuszritmus"
    assert record.mapped_label == "N"
    assert record.signal.ndim == 1
    assert record.signal.dtype == np.float32
    assert len(record.signal) == 120
    assert record.signal[0] == pytest.approx(10.948, rel=1e-4)
    assert record.signal[1] == pytest.approx(-0.332, rel=1e-4)


def test_parse_english_decimal_dot_csv(tmp_path: Path) -> None:
    """Angol tizedespontos Apple Watch CSV beolvasása lemezről."""
    csv_text = (
        "Name,Jane Doe\n"
        "Date of Birth,1985-05-05\n"
        "Recorded Date,2026-02-01 08:00:00 +0000\n"
        "Classification,Atrial Fibrillation\n"
        "Sample Rate,512.00 Hz\n"
        "Unit,µV\n"
        "\n"
        "12.500\n"
        "-1.250\n"
        + _make_sample_rows(118, decimal_comma=False)
    )
    csv_path = tmp_path / "en_sample.csv"
    csv_path.write_text(csv_text, encoding="utf-8-sig")

    record = load_apple_watch_csv(csv_path)

    assert record.filename == "en_sample.csv"
    assert record.fs == pytest.approx(512.0)
    assert record.unit == "µV"
    assert record.apple_classification == "Atrial Fibrillation"
    assert record.mapped_label == "A"
    assert record.signal.dtype == np.float32
    assert len(record.signal) == 120
    assert record.signal[0] == pytest.approx(12.5, rel=1e-4)
    assert record.signal[1] == pytest.approx(-1.25, rel=1e-4)


def test_privacy_no_pii_stored() -> None:
    """Az `AppleWatchRecord` nem tartalmazhat személyes (PII) mezőt vagy értéket."""
    secret_name = "Nagy Kovács Titkos"
    secret_dob = "1988-09-17"
    secret_date = "2026-03-14 21:44:12 +0100"
    csv_text = (
        f"Név,{secret_name}\n"
        f"Születési dátum,{secret_dob}\n"
        f"Rögzítés dátuma,{secret_date}\n"
        "Osztályozás,Szinuszritmus\n"
        "Mintavételezés,512 hertz\n"
        "Egység,µV\n\n"
        + _make_sample_rows(110, decimal_comma=True)
    )
    record = parse_apple_watch_csv_text(csv_text, filename="anon.csv")

    field_names = {f.name for f in fields(AppleWatchRecord)}
    assert field_names == {
        "filename",
        "signal",
        "fs",
        "unit",
        "apple_classification",
        "mapped_label",
    }
    serialized = repr(record)
    for secret in (secret_name, secret_dob, secret_date):
        assert secret not in serialized


@pytest.mark.parametrize(
    ("raw_label", "expected"),
    [
        ("Szinuszritmus", "N"),
        ("  sinus rhythm ", "N"),
        ("Pitvarfibrilláció", "A"),
        ("Atrial Fibrillation (High Heart Rate)", "A"),
        ("Gyenge felvétel", "~"),
        ("Poor Recording", "~"),
        ("Nem meghatározható", "O"),
        ("Inconclusive", "O"),
        ("Alacsony pulzusszám", "O"),
        ("Magas pulzusszám", "O"),
        ("Low Heart Rate", "O"),
        ("High Heart Rate", "O"),
        ("Ismeretlen érték", None),
        ("", None),
        (None, None),
    ],
)
def test_map_apple_classification(raw_label: str | None, expected: str | None) -> None:
    """HU/EN osztályozás-leképezés tesztelése kis/nagybetű-függetlenül."""
    assert map_apple_classification(raw_label) == expected


@pytest.mark.parametrize(
    "bad_csv",
    [
        "",
        "Osztályozás,Szinuszritmus\nMintavételezés,512 hertz\n\n1,0\n2,0\n",
        "Osztályozás,Szinuszritmus\n\n" + _make_sample_rows(120, decimal_comma=True),
        "Mintavételezés,0 hertz\n\n" + _make_sample_rows(120, decimal_comma=True),
    ],
)
def test_invalid_or_empty_csv_raises_value_error(bad_csv: str) -> None:
    """Üres, túl rövid vagy hiányzó/hibás mintavételezésű CSV esetén ValueError."""
    with pytest.raises(ValueError):
        parse_apple_watch_csv_text(bad_csv)


def test_load_missing_csv_raises_file_not_found(tmp_path: Path) -> None:
    """Nem létező fájlra FileNotFoundError kivétel."""
    with pytest.raises(FileNotFoundError):
        load_apple_watch_csv(tmp_path / "does_not_exist.csv")


class _DummyTorchModel(nn.Module):
    """Determinisztikus teszt PyTorch modell a 4 EKG osztályhoz."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        logits = torch.tensor([3.0, 0.5, 0.2, -1.0], dtype=x.dtype, device=x.device)
        return logits.unsqueeze(0).repeat(batch_size, 1)


def test_predict_signal_all_models_with_dummy_models() -> None:
    """Többmodelles inferencia dummy PyTorch + scikit-learn modellekkel."""
    rng = np.random.default_rng(42)
    fs = 512.0
    t = np.arange(int(fs * 12.0), dtype=np.float32) / fs
    signal = (np.sin(2.0 * np.pi * 1.2 * t) + 0.1 * rng.standard_normal(t.size)).astype(np.float32)

    x_dummy = rng.standard_normal((24, len(FEATURE_NAMES))).astype(np.float32)
    y_dummy = np.tile(np.arange(4, dtype=np.int64), 6)
    rf_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=10, random_state=42)),
        ]
    )
    rf_pipeline.fit(x_dummy, y_dummy)

    models: dict[str, object] = {
        "Dummy Torch": _DummyTorchModel(),
        "Dummy RF": rf_pipeline,
    }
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
        "windowing": {
            "window_sec": 9.0,
            "eval_stride_sec": 4.5,
        },
    }

    processed, results = predict_signal_all_models(
        signal=signal,
        orig_fs=fs,
        models=models,
        preprocess_cfg=preprocess_cfg,
        device=torch.device("cpu"),
    )

    assert processed.ndim == 1
    assert processed.dtype == np.float32
    assert np.all(np.isfinite(processed))
    assert set(results.keys()) == {"Dummy Torch", "Dummy RF"}

    for name in ("Dummy Torch", "Dummy RF"):
        res = results[name]
        assert res["pred_label"] in CLASS_LABELS
        assert 0.0 <= float(res["confidence"]) <= 1.0
        probs = res["probs"]
        assert isinstance(probs, dict)
        assert list(probs.keys()) == CLASS_LABELS
        assert sum(float(v) for v in probs.values()) == pytest.approx(1.0, abs=1e-5)

    assert results["Dummy Torch"]["pred_label"] == "N"

    _, filtered = predict_signal_all_models(
        signal=signal,
        orig_fs=fs,
        models=models,
        preprocess_cfg=preprocess_cfg,
        device=torch.device("cpu"),
        selected_models=["Dummy RF"],
    )
    assert list(filtered.keys()) == ["Dummy RF"]
