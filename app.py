"""Streamlit webes felület Apple Watch CSV és PhysioNet teszt EKG-felvételek osztályozásához."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml
from matplotlib.figure import Figure

from ecg_project.data.apple_watch import parse_apple_watch_csv_text
from ecg_project.data.physionet import IDX_TO_LABEL, load_physionet_record
from ecg_project.evaluation.inference import (
    MODEL_ORDER,
    load_all_models,
    predict_signal_all_models,
)
from ecg_project.preprocessing.signal import extract_window

PROJECT_ROOT = Path(__file__).resolve().parent
SPLITS_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "splits.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training2017"
PREPROCESS_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"

SOURCE_APPLE_UPLOAD = "Apple Watch CSV feltöltése"
SOURCE_TEST_SPLIT = "PhysioNet teszthalmaz (test)"

RESNET_BIGRU_NAME = "1D ResNet + BiGRU"
RESNET18_NAME = "2D Spectrogram ResNet18"

CLASS_LABELS: tuple[str, ...] = ("N", "O", "A", "~")
CLASS_NAMES_HU: dict[str, str] = {
    "N": "Normál (N)",
    "O": "Egyéb ritmus (O)",
    "A": "Pitvarfibrilláció (A)",
    "~": "Zajos (~)",
}
CLASS_COLORS: dict[str, str] = {
    "N": "#2a9d8f",
    "O": "#e9c46a",
    "A": "#e76f51",
    "~": "#6c757d",
}


@dataclass(frozen=True)
class EcgInput:
    """Egységes bemeneti EKG-felvétel a webes felület élő kiértékeléséhez."""

    name: str
    signal: np.ndarray
    fs: float
    unit: str
    reference_label: str
    label_metric_title: str


def format_apple_label(apple_classification: str | None, mapped_label: str | None) -> str:
    """Olvasható szöveggé formázza az Apple Watch osztályozást és a leképezett címkét."""
    if apple_classification and mapped_label:
        return f"{apple_classification} ({mapped_label})"
    if apple_classification:
        return apple_classification
    if mapped_label:
        return CLASS_NAMES_HU.get(mapped_label, mapped_label)
    return "Nincs címke"


def load_test_split_records(splits_csv: Path = SPLITS_CSV_PATH) -> pd.DataFrame:
    """Beolvassa a `splits.csv` fájlból kizárólag a `test` halmaz rekordjait és címkéit."""
    path = Path(splits_csv)
    if not path.is_file():
        return pd.DataFrame(columns=["record_id", "label"])
    splits_df = pd.read_csv(path, dtype=str)
    test_df = splits_df.loc[splits_df["split"] == "test", ["record_id", "label"]]
    return test_df.sort_values("record_id").reset_index(drop=True)


def load_physionet_test_input(
    record_id: str,
    true_label: str,
    raw_dir: Path = RAW_DIR,
) -> EcgInput:
    """Betölt egy független PhysioNet tesztrekordot nyers idősorral élő modellfuttatáshoz."""
    signal, fs = load_physionet_record(Path(raw_dir) / record_id)
    return EcgInput(
        name=record_id,
        signal=signal,
        fs=fs,
        unit="mV",
        reference_label=CLASS_NAMES_HU.get(true_label, true_label),
        label_metric_title="Valódi címke (test)",
    )


def load_apple_upload_input(uploaded_file: object) -> EcgInput:
    """Beolvas egy feltöltött Apple Watch EKG CSV fájlt PII-mentesen."""
    raw_bytes = uploaded_file.getvalue()  # type: ignore[attr-defined]
    text = raw_bytes.decode("utf-8-sig")
    rec = parse_apple_watch_csv_text(text, filename=str(uploaded_file.name))  # type: ignore[attr-defined]
    return EcgInput(
        name=rec.filename,
        signal=rec.signal,
        fs=rec.fs,
        unit=rec.unit,
        reference_label=format_apple_label(rec.apple_classification, rec.mapped_label),
        label_metric_title="Apple Watch címke",
    )


def build_prediction_dataframe(results: dict[str, dict[str, object]]) -> pd.DataFrame:
    """Összefoglaló táblázatot épít a modellek predikcióiból és osztályvalószínűségeiből."""
    rows: list[dict[str, object]] = []
    for model_name, item in results.items():
        pred_label = str(item["pred_label"])
        confidence = float(item["confidence"]) * 100.0
        probs = item["probs"]
        assert isinstance(probs, dict)

        row: dict[str, object] = {
            "Modell": model_name,
            "Predikció": CLASS_NAMES_HU.get(pred_label, pred_label),
            "Konfidencia (%)": round(confidence, 2),
        }
        for label in CLASS_LABELS:
            row[f"{label} (%)"] = round(float(probs.get(label, 0.0)) * 100.0, 2)
        rows.append(row)

    return pd.DataFrame(rows)


def build_probability_chart(results: dict[str, dict[str, object]]) -> Figure:
    """Csoportosított vízszintes sávdiagramot készít a modellek osztályvalószínűségeiről."""
    model_names = list(results.keys())
    n_models = len(model_names)
    n_classes = len(CLASS_LABELS)

    fig_height = max(3.6, 1.45 * n_models + 1.2)
    fig, ax = plt.subplots(figsize=(9.5, fig_height))

    y_base = np.arange(n_models, dtype=float)
    bar_height = 0.19
    offsets = (np.arange(n_classes) - (n_classes - 1) / 2.0) * bar_height

    for cls_idx, label in enumerate(CLASS_LABELS):
        values = []
        for model_name in model_names:
            probs = results[model_name]["probs"]
            assert isinstance(probs, dict)
            values.append(float(probs.get(label, 0.0)) * 100.0)

        positions = y_base + offsets[cls_idx]
        bars = ax.barh(
            positions,
            values,
            height=bar_height * 0.9,
            label=CLASS_NAMES_HU[label],
            color=CLASS_COLORS[label],
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, val in zip(bars, values, strict=True):
            if val >= 0.5:
                ax.text(
                    val + 1.0,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{val:.1f}%",
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color="#1f2937",
                )

    ax.set_yticks(y_base)
    ax.set_yticklabels(model_names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 112.0)
    ax.set_xlabel("Osztályvalószínűség (%)", fontsize=10)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=n_classes,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout()
    return fig


def build_ecg_figure(
    signal: np.ndarray,
    fs: float,
    title: str,
    ylabel: str,
    max_sec: float = 10.0,
    color: str = "#1d3557",
) -> Figure:
    """Időtartománybeli EKG hullámforma-ábrát készít legfeljebb `max_sec` másodpercről."""
    n_samples = min(len(signal), max(1, round(max_sec * fs)))
    segment = np.asarray(signal[:n_samples], dtype=np.float32)
    time_sec = np.arange(n_samples, dtype=np.float32) / float(fs)

    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    ax.plot(time_sec, segment, color=color, linewidth=1.0)
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel("Idő (mp)", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_xlim(0.0, float(time_sec[-1]) if n_samples > 1 else max_sec)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def build_gradcam_1d_figure(
    window_signal: np.ndarray,
    cam_1d: np.ndarray,
    fs: float,
    pred_label: str,
    confidence: float,
) -> Figure:
    """1D Grad-CAM hőtérképet rajzol a 9 másodperces EKG-ablak hátterére."""
    n_samples = len(window_signal)
    duration_sec = n_samples / float(fs)
    time_sec = np.arange(n_samples, dtype=np.float32) / float(fs)
    y_min = float(np.min(window_signal)) - 0.5
    y_max = float(np.max(window_signal)) + 0.5
    if y_min == y_max:
        y_min, y_max = -1.0, 1.0

    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    heat = ax.imshow(
        np.asarray(cam_1d, dtype=np.float32)[np.newaxis, :],
        cmap="YlOrRd",
        alpha=0.55,
        aspect="auto",
        extent=[0.0, duration_sec, y_min, y_max],
        vmin=0.0,
        vmax=1.0,
    )
    ax.plot(time_sec, window_signal, color="#111827", linewidth=1.0)
    ax.set_title(
        f"{RESNET_BIGRU_NAME} – 1D Grad-CAM | "
        f"Predikció: {CLASS_NAMES_HU.get(pred_label, pred_label)} ({confidence * 100:.1f}%)",
        fontsize=10.5,
        pad=8,
    )
    ax.set_xlabel("Idő a középső ablakban (mp)", fontsize=9.5)
    ax.set_ylabel("Normalizált amplitúdó", fontsize=9.5)
    ax.set_xlim(0.0, duration_sec)
    ax.set_ylim(y_min, y_max)
    fig.colorbar(heat, ax=ax, label="Grad-CAM intenzitás", pad=0.015)
    fig.tight_layout()
    return fig


def build_gradcam_2d_figure(
    spec_2d: np.ndarray,
    cam_2d: np.ndarray,
    duration_sec: float,
    pred_label: str,
    confidence: float,
    max_freq_hz: float = 45.0,
) -> Figure:
    """2D spektrogramot és rávetített Grad-CAM hőtérképet készít a ResNet18 modellhez."""
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    extent = [0.0, duration_sec, 0.0, max_freq_hz]
    ax.imshow(
        np.asarray(spec_2d, dtype=np.float32),
        cmap="magma",
        origin="lower",
        aspect="auto",
        extent=extent,
    )
    overlay = ax.imshow(
        np.asarray(cam_2d, dtype=np.float32),
        cmap="turbo",
        alpha=0.45,
        origin="lower",
        aspect="auto",
        extent=extent,
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_title(
        f"{RESNET18_NAME} – 2D Grad-CAM | "
        f"Predikció: {CLASS_NAMES_HU.get(pred_label, pred_label)} ({confidence * 100:.1f}%)",
        fontsize=10.5,
        pad=8,
    )
    ax.set_xlabel("Idő a középső ablakban (mp)", fontsize=9.5)
    ax.set_ylabel("Frekvencia (Hz)", fontsize=9.5)
    fig.colorbar(overlay, ax=ax, label="Grad-CAM intenzitás", pad=0.02)
    fig.tight_layout()
    return fig


@st.cache_resource
def _get_config() -> dict[str, object]:
    """Egyszer betölti az előfeldolgozási YAML konfigurációt."""
    with PREPROCESS_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return dict(yaml.safe_load(handle))


@st.cache_resource
def _get_models() -> tuple[torch.device, dict[str, object]]:
    """Egyszer betölti mind a 4 tanított modellt CUDA-ra (ha elérhető), különben CPU-ra."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_all_models(device=device, project_root=PROJECT_ROOT)
    return device, models


@st.cache_data
def _get_test_split_df() -> pd.DataFrame:
    """Gyorsítótárazva betölti a független `test` halmaz rekordlistáját."""
    return load_test_split_records()


def _format_class_filter(option: str) -> str:
    """Olvasható feliratot ad a teszthalmaz osztályszűrőjéhez."""
    if option == "Összes":
        return "Összes osztály"
    return CLASS_NAMES_HU.get(option, option)


def _render_gradcam_section(
    processed_signal: np.ndarray,
    models: dict[str, object],
    selected_models: list[str],
    preprocess_cfg: dict[str, object],
    device: torch.device,
) -> None:
    """Kiszámítja és megjeleníti az 1D és/vagy 2D Grad-CAM magyarázatot a középső 9 mp ablakon."""
    from ecg_project.explainability.gradcam import compute_gradcam_1d, compute_gradcam_2d

    st.subheader("Grad-CAM magyarázat (középső 9 mp ablak)")
    has_1d = RESNET_BIGRU_NAME in selected_models and RESNET_BIGRU_NAME in models
    has_2d = RESNET18_NAME in selected_models and RESNET18_NAME in models

    if not has_1d and not has_2d:
        st.info(
            "A Grad-CAM magyarázathoz válaszd ki az oldalsávban a "
            f"{RESNET_BIGRU_NAME} vagy a {RESNET18_NAME} modellt."
        )
        return

    sig_cfg = preprocess_cfg.get("signal", {})
    win_cfg = preprocess_cfg.get("windowing", {})
    assert isinstance(sig_cfg, dict) and isinstance(win_cfg, dict)
    target_fs = float(sig_cfg.get("target_fs", 300.0))
    window_sec = float(win_cfg.get("window_sec", 9.0))
    window_samples = round(window_sec * target_fs)

    center_window = extract_window(processed_signal, window_samples=window_samples, mode="center")
    signal_tensor = (
        torch.from_numpy(center_window.copy())
        .to(device=device, dtype=torch.float32)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    if has_1d:
        model_1d = models[RESNET_BIGRU_NAME]
        cam_1d, pred_idx_1d, conf_1d = compute_gradcam_1d(
            model_1d,  # type: ignore[arg-type]
            model_1d.encoder[-1],  # type: ignore[attr-defined]
            signal_tensor,
        )
        pred_label_1d = IDX_TO_LABEL[pred_idx_1d]
        fig_1d = build_gradcam_1d_figure(
            window_signal=center_window,
            cam_1d=cam_1d,
            fs=target_fs,
            pred_label=pred_label_1d,
            confidence=conf_1d,
        )
        st.pyplot(
            fig_1d,
            clear_figure=True,
            width="stretch",
            alt=(
                f"1D Grad-CAM hőtérkép a középső 9 másodperces EKG-ablakon "
                f"({CLASS_NAMES_HU.get(pred_label_1d, pred_label_1d)}, {conf_1d * 100:.1f}%)"
            ),
        )
        plt.close(fig_1d)

    if has_2d:
        model_2d = models[RESNET18_NAME]
        spec_2d, cam_2d, pred_idx_2d, conf_2d = compute_gradcam_2d(
            model_2d,  # type: ignore[arg-type]
            model_2d.backbone.layer4,  # type: ignore[attr-defined]
            signal_tensor,
        )
        pred_label_2d = IDX_TO_LABEL[pred_idx_2d]
        fig_2d = build_gradcam_2d_figure(
            spec_2d=spec_2d,
            cam_2d=cam_2d,
            duration_sec=window_sec,
            pred_label=pred_label_2d,
            confidence=conf_2d,
        )
        st.pyplot(
            fig_2d,
            clear_figure=True,
            width="stretch",
            alt=(
                f"2D spektrogram Grad-CAM hőtérkép a középső 9 másodperces ablakon "
                f"({CLASS_NAMES_HU.get(pred_label_2d, pred_label_2d)}, {conf_2d * 100:.1f}%)"
            ),
        )
        plt.close(fig_2d)


def render_app() -> None:
    """Kirajzolja a teljes Streamlit EKG-osztályozó alkalmazást."""
    st.set_page_config(
        page_title="EKG Ritmusosztályozó – Interaktív Teszt",
        layout="wide",
    )

    st.title("EKG ritmusosztályozó – interaktív teszt")
    st.caption(
        "PhysioNet 2017 adathalmazon tanított modellek élő kiértékelése feltöltött Apple Watch "
        "CSV-n vagy a független PhysioNet teszthalmaz rekordjain. Oktatási célú bemutató, nem "
        "orvostechnikai eszköz."
    )

    with st.sidebar:
        st.header("Beállítások")
        source_mode = st.radio(
            "Bemenet forrása",
            options=[SOURCE_APPLE_UPLOAD, SOURCE_TEST_SPLIT],
            key="input_source",
        )

        uploaded_file: object | None = None
        selected_test_id: str | None = None
        selected_test_label: str | None = None

        if source_mode == SOURCE_APPLE_UPLOAD:
            uploaded_file = st.file_uploader(
                "Apple Watch EKG CSV feltöltése",
                type=["csv"],
                key="csv_file_uploader",
            )
        else:
            test_df = _get_test_split_df()
            if test_df.empty:
                st.warning("Nem található a teszthalmaz (data/processed/splits.csv).")
            else:
                class_filter = st.selectbox(
                    "Osztály szűrő",
                    options=["Összes", "A", "N", "O", "~"],
                    format_func=_format_class_filter,
                    key="test_class_filter",
                )
                filtered_df = (
                    test_df
                    if class_filter == "Összes"
                    else test_df.loc[test_df["label"] == class_filter]
                )
                if filtered_df.empty:
                    st.warning("Nincs rekord a kiválasztott osztályban.")
                else:
                    label_by_id = dict(
                        zip(
                            filtered_df["record_id"].astype(str),
                            filtered_df["label"].astype(str),
                            strict=True,
                        )
                    )
                    selected_test_id = st.selectbox(
                        "Teszt rekord kiválasztása",
                        options=list(label_by_id.keys()),
                        format_func=lambda rid: f"{rid} ({label_by_id[rid]})",
                        key="test_record_select",
                    )
                    if selected_test_id is not None:
                        selected_test_label = label_by_id[selected_test_id]

        selected_models = st.multiselect(
            "Modellek kiválasztása",
            options=MODEL_ORDER,
            default=MODEL_ORDER,
            key="selected_models",
        )

        show_gradcam = st.checkbox(
            "Grad-CAM magyarázat megjelenítése",
            value=False,
            key="show_gradcam",
        )

    try:
        if source_mode == SOURCE_APPLE_UPLOAD:
            ecg_input = load_apple_upload_input(uploaded_file) if uploaded_file is not None else None
        elif selected_test_id is not None and selected_test_label is not None:
            ecg_input = load_physionet_test_input(selected_test_id, selected_test_label)
        else:
            ecg_input = None
    except (FileNotFoundError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Nem sikerült beolvasni a felvételt: {exc}")
        return

    if ecg_input is None:
        st.info(
            "Tölts fel egy Apple Watch EKG CSV-fájlt, vagy válassz a PhysioNet teszthalmazból "
            "az oldalsávban."
        )
        return

    if not selected_models:
        st.warning("Válassz ki legalább egy modellt az oldalsávban a kiértékeléshez.")
        return

    preprocess_cfg = _get_config()
    device, models = _get_models()

    sig_cfg = preprocess_cfg.get("signal", {})
    assert isinstance(sig_cfg, dict)
    target_fs = float(sig_cfg.get("target_fs", 300.0))

    processed_signal, results = predict_signal_all_models(
        ecg_input.signal,
        orig_fs=ecg_input.fs,
        models=models,
        preprocess_cfg=preprocess_cfg,
        device=device,
        selected_models=selected_models,
    )

    duration_sec = len(ecg_input.signal) / ecg_input.fs
    fs_display = (
        f"{ecg_input.fs:.0f} Hz → {target_fs:.0f} Hz"
        if abs(ecg_input.fs - target_fs) > 1e-3
        else f"{ecg_input.fs:.0f} Hz"
    )
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Felvétel", ecg_input.name)
    kpi_cols[1].metric("Hossz", f"{duration_sec:.1f} mp")
    kpi_cols[2].metric("Mintavételezés", fs_display)
    kpi_cols[3].metric(ecg_input.label_metric_title, ecg_input.reference_label)

    st.subheader("Modell-predikciók és osztályvalószínűségek")
    summary_df = build_prediction_dataframe(results)
    st.dataframe(
        summary_df,
        hide_index=True,
        column_config={
            "Konfidencia (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "N (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "O (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "A (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "~ (%)": st.column_config.NumberColumn(format="%.1f%%"),
        },
        alt="A kiválasztott EKG-modellek prediktált osztályai és osztályvalószínűségei százalékban",
    )

    prob_fig = build_probability_chart(results)
    st.pyplot(
        prob_fig,
        clear_figure=True,
        width="stretch",
        alt="Csoportosított vízszintes sávdiagram a modellek N, O, A és ~ osztályvalószínűségeiről",
    )
    plt.close(prob_fig)

    st.subheader("Előfeldolgozott EKG jel (10 mp részlet)")
    ecg_fig = build_ecg_figure(
        signal=processed_signal,
        fs=target_fs,
        title=f"Előfeldolgozott EKG jel – {ecg_input.name} ({target_fs:.0f} Hz, 0.5–40 Hz szűrés)",
        ylabel="Normalizált amplitúdó",
        max_sec=10.0,
    )
    st.pyplot(
        ecg_fig,
        clear_figure=True,
        width="stretch",
        alt=f"A(z) {ecg_input.name} felvétel első 10 másodperces előfeldolgozott EKG hullámformája",
    )
    plt.close(ecg_fig)

    with st.expander(
        "Nyers EKG jel megtekintése (10 mp részlet)",
        on_change="rerun",
        key="raw_signal_expander",
    ) as raw_exp:
        if raw_exp.open:
            raw_fig = build_ecg_figure(
                signal=ecg_input.signal,
                fs=ecg_input.fs,
                title=f"Nyers EKG jel – {ecg_input.name} ({ecg_input.fs:.0f} Hz)",
                ylabel=f"Amplitúdó ({ecg_input.unit})",
                max_sec=10.0,
                color="#457b9d",
            )
            st.pyplot(
                raw_fig,
                clear_figure=True,
                width="stretch",
                alt=f"A(z) {ecg_input.name} felvétel nyers EKG hullámformájának első 10 másodperce",
            )
            plt.close(raw_fig)

    if show_gradcam:
        _render_gradcam_section(
            processed_signal=processed_signal,
            models=models,
            selected_models=selected_models,
            preprocess_cfg=preprocess_cfg,
            device=device,
        )


if __name__ == "__main__":
    render_app()
