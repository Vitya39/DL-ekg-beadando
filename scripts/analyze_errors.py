"""CLI script a teszthalmaz predikcióinak hibaelemzéséhez."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ecg_project.evaluation.error_analysis import (
    analyze_errors_by_duration,
    find_high_confidence_errors,
    plot_error_rate_by_duration,
    plot_high_confidence_errors,
    summarize_confusion_pairs,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_CSV_PATH = PROJECT_ROOT / "reports" / "test_predictions_best.csv"
PREPROCESS_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "training2017"

SUMMARY_JSON_PATH = PROJECT_ROOT / "reports" / "error_analysis_summary.json"
DURATION_PLOT_PATH = PROJECT_ROOT / "reports" / "figures" / "error_analysis_by_duration.png"
EXAMPLES_PLOT_PATH = PROJECT_ROOT / "reports" / "figures" / "error_analysis_examples.png"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    assert isinstance(data, dict)
    return data


def main() -> None:
    """Elvégzi a konfúziós, hosszalapú és magas konfidenciájú hibaelemzést."""
    predictions_df = pd.read_csv(PREDICTIONS_CSV_PATH)
    preprocess_cfg = _load_yaml(PREPROCESS_CONFIG_PATH)

    total_records = len(predictions_df)
    total_errors = int((~predictions_df["correct"].astype(bool)).sum())
    overall_error_rate_pct = (total_errors / total_records * 100.0) if total_records > 0 else 0.0

    confusion_df = summarize_confusion_pairs(predictions_df)
    duration_df = analyze_errors_by_duration(predictions_df, RAW_DIR)
    high_conf_df = find_high_confidence_errors(predictions_df, min_confidence=0.80, top_k=10)

    print(
        f"Összes teszt rekord: {total_records} | "
        f"Tévesztések: {total_errors} ({overall_error_rate_pct:.2f}%)"
    )

    print("\nLeggyakoribb tévesztési párok:")
    for _, row in confusion_df.head(6).iterrows():
        print(
            f"  {row['true_label']} -> {row['pred_label']}: "
            f"{int(row['count'])} ({float(row['share_of_errors_pct']):.1f}%)"
        )

    print("\nHibaarány felvételhossz szerint:")
    for _, row in duration_df.iterrows():
        print(
            f"  {row['bucket']:<6} | n={int(row['count']):4d} | "
            f"Acc={float(row['accuracy']) * 100:5.1f}% | "
            f"Hiba={float(row['error_rate_pct']):5.1f}%"
        )

    print(f"\nMagas konfidenciájú (>=80%) tévesztések (top {len(high_conf_df)}):")
    for _, row in high_conf_df.iterrows():
        print(
            f"  {row['record_id']} | {row['true_label']} -> {row['pred_label']} | "
            f"conf={float(row['confidence']) * 100:.1f}%"
        )

    summary_payload = {
        "total_records": total_records,
        "total_errors": total_errors,
        "overall_error_rate_pct": round(overall_error_rate_pct, 4),
        "confusion_pairs": confusion_df.to_dict(orient="records"),
        "by_duration": duration_df.to_dict(orient="records"),
        "high_confidence_errors": high_conf_df.to_dict(orient="records"),
    }
    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)

    plot_error_rate_by_duration(duration_df, DURATION_PLOT_PATH)
    if not high_conf_df.empty:
        plot_high_confidence_errors(
            high_conf_df,
            raw_dir=RAW_DIR,
            preprocess_cfg=preprocess_cfg,
            output_path=EXAMPLES_PLOT_PATH,
            max_examples=4,
        )

    print(f"\nÖsszefoglaló: {SUMMARY_JSON_PATH}")
    print(f"Ábrák:        {DURATION_PLOT_PATH}, {EXAMPLES_PLOT_PATH}")


if __name__ == "__main__":
    main()
