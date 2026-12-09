"""CLI script 1D (ResNet+BiGRU) és 2D (Spectrogram ResNet18) Grad-CAM ábrákhoz."""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from ecg_project.data.physionet import IDX_TO_LABEL, load_physionet_record
from ecg_project.explainability.gradcam import (
    compute_gradcam_1d,
    compute_gradcam_2d,
    plot_gradcam_1d_examples,
    plot_gradcam_2d_examples,
)
from ecg_project.models.resnet_bigru import ResNetBiGRU
from ecg_project.models.spectrogram_resnet import SpectrogramResNet18
from ecg_project.preprocessing.signal import extract_window, preprocess_signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_CSV_PATH = PROJECT_ROOT / "reports" / "test_predictions_best.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training2017"

PREPROCESS_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
RESNET_BIGRU_CONFIG_PATH = PROJECT_ROOT / "configs" / "train_resnet_bigru.yaml"
RESNET18_CONFIG_PATH = PROJECT_ROOT / "configs" / "train_spectrogram_resnet18.yaml"

RESNET_BIGRU_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "resnet_bigru_best.pt"
RESNET18_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "spectrogram_resnet18_ft_best.pt"

OUTPUT_1D_PLOT = PROJECT_ROOT / "reports" / "figures" / "gradcam_1d_examples.png"
OUTPUT_2D_PLOT = PROJECT_ROOT / "reports" / "figures" / "gradcam_2d_examples.png"

CLASS_PROB_COL: dict[str, str] = {
    "N": "prob_N",
    "O": "prob_O",
    "A": "prob_A",
    "~": "prob_noisy",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict)
    return data


def _select_candidate_ids(predictions_df: pd.DataFrame, max_candidates: int = 10) -> dict[str, list[str]]:
    """Osztályonként összegyűjti a legmagabiztosabb, helyesen osztályozott teszt rekordokat."""
    candidates_by_class: dict[str, list[str]] = {}
    correct_df = predictions_df.loc[predictions_df["correct"].astype(bool)]

    for label, prob_col in CLASS_PROB_COL.items():
        candidates = correct_df.loc[correct_df["true_label"].astype(str) == label]
        if candidates.empty:
            candidates = predictions_df.loc[predictions_df["true_label"].astype(str) == label]
        top_ids = (
            candidates.sort_values(by=prob_col, ascending=False)
            .head(max_candidates)["record_id"]
            .astype(str)
            .tolist()
        )
        candidates_by_class[label] = top_ids
    return candidates_by_class


def main() -> None:
    """Lefuttatja az 1D és 2D Grad-CAM elemzést 1-1 teszt példán osztályonként."""
    preprocess_cfg = _load_yaml(PREPROCESS_CONFIG_PATH)
    bigru_cfg = _load_yaml(RESNET_BIGRU_CONFIG_PATH)
    resnet18_cfg = _load_yaml(RESNET18_CONFIG_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eszköz: {device}")

    sig_cfg = preprocess_cfg["signal"]
    target_fs = float(sig_cfg["target_fs"])
    lowcut = float(sig_cfg["bandpass_low_hz"])
    highcut = float(sig_cfg["bandpass_high_hz"])
    filter_order = int(sig_cfg["filter_order"])
    norm_method = str(sig_cfg["norm_method"])
    norm_eps = float(sig_cfg["norm_eps"])
    clip_raw = sig_cfg.get("clip_value")
    clip_value = float(clip_raw) if clip_raw is not None else None
    window_sec = float(preprocess_cfg["windowing"]["window_sec"])
    window_samples = round(window_sec * target_fs)

    bigru_model = ResNetBiGRU(
        num_classes=int(bigru_cfg["num_classes"]),
        gru_hidden=int(bigru_cfg["gru_hidden"]),
        gru_layers=int(bigru_cfg["gru_layers"]),
        dropout=float(bigru_cfg["dropout"]),
    ).to(device)
    bigru_model.load_state_dict(
        torch.load(RESNET_BIGRU_CHECKPOINT, map_location=device, weights_only=True)
    )
    bigru_model.eval()

    image_size = (int(resnet18_cfg["image_size"][0]), int(resnet18_cfg["image_size"][1]))
    resnet18_model = SpectrogramResNet18(
        num_classes=int(resnet18_cfg["num_classes"]),
        pretrained=False,
        dropout=float(resnet18_cfg["dropout"]),
        fs=target_fs,
        image_size=image_size,
    ).to(device)
    resnet18_model.load_state_dict(
        torch.load(RESNET18_CHECKPOINT, map_location=device, weights_only=True)
    )
    resnet18_model.eval()

    predictions_df = pd.read_csv(PREDICTIONS_CSV_PATH)
    candidates_by_class = _select_candidate_ids(predictions_df)

    examples_1d: list[dict[str, object]] = []
    examples_2d: list[dict[str, object]] = []

    for true_label, candidate_ids in candidates_by_class.items():
        chosen_1d: dict[str, object] | None = None
        chosen_2d: dict[str, object] | None = None

        for record_id in candidate_ids:
            raw_signal, orig_fs = load_physionet_record(RAW_DIR / record_id)
            processed = preprocess_signal(
                raw_signal,
                orig_fs=orig_fs,
                target_fs=target_fs,
                lowcut=lowcut,
                highcut=highcut,
                filter_order=filter_order,
                norm_method=norm_method,  # type: ignore[arg-type]
                norm_eps=norm_eps,
                clip_value=clip_value,
            )
            window = extract_window(processed, window_samples=window_samples, mode="center")
            signal_tensor = (
                torch.from_numpy(window.copy())
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device, dtype=torch.float32)
            )

            cam_1d, pred_1d_idx, conf_1d = compute_gradcam_1d(
                bigru_model,
                bigru_model.encoder[-1],
                signal_tensor,
            )
            spec_2d, cam_2d, pred_2d_idx, conf_2d = compute_gradcam_2d(
                resnet18_model,
                resnet18_model.backbone.layer4,
                signal_tensor,
            )

            entry_1d: dict[str, object] = {
                "record_id": record_id,
                "true_label": true_label,
                "pred_label": IDX_TO_LABEL[pred_1d_idx],
                "confidence": conf_1d,
                "signal": window,
                "cam": cam_1d,
            }
            entry_2d: dict[str, object] = {
                "record_id": record_id,
                "true_label": true_label,
                "pred_label": IDX_TO_LABEL[pred_2d_idx],
                "confidence": conf_2d,
                "spectrogram": spec_2d,
                "cam": cam_2d,
            }
            if chosen_1d is None:
                chosen_1d, chosen_2d = entry_1d, entry_2d
            if float(cam_1d.max()) > 0.0 and float(cam_2d.max()) > 0.0:
                chosen_1d, chosen_2d = entry_1d, entry_2d
                break

        assert chosen_1d is not None and chosen_2d is not None
        print(
            f"Osztály {true_label} ({chosen_1d['record_id']}) | "
            f"1D ResNet+BiGRU: {chosen_1d['pred_label']} "
            f"({float(chosen_1d['confidence']) * 100:.1f}%) | "
            f"2D ResNet18: {chosen_2d['pred_label']} "
            f"({float(chosen_2d['confidence']) * 100:.1f}%)"
        )
        examples_1d.append(chosen_1d)
        examples_2d.append(chosen_2d)

    plot_gradcam_1d_examples(examples_1d, OUTPUT_1D_PLOT, fs=target_fs)
    plot_gradcam_2d_examples(examples_2d, OUTPUT_2D_PLOT, duration_sec=window_sec, max_freq_hz=45.0)
    print(f"\nMentett ábrák: {OUTPUT_1D_PLOT}, {OUTPUT_2D_PLOT}")


if __name__ == "__main__":
    main()
