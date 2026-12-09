"""CLI script a rétegzett train/val/test felosztás legenerálásához."""

from pathlib import Path

import yaml

from ecg_project.splits.split import create_stratified_splits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
DEFAULT_REFERENCE_CSV = PROJECT_ROOT / "data" / "raw" / "REFERENCE-v3.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "splits.csv"


def main() -> None:
    """Beolvassa a konfigurációt, legenerálja a `splits.csv`-t és kiírja az eloszlást.

    Feladatok:
        1. `configs/preprocessing.yaml` beolvasása (`yaml.safe_load`).
        2. `create_stratified_splits(...)` meghívása a konfig `seed` és `splits` értékeivel.
        3. Eredmény mentése `data/processed/splits.csv` fájlba (szülő mappa létrehozásával).
        4. Halmazonkénti (`train`/`val`/`test`) osztályeloszlás (darabszám és arány) kiírása.
    """
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    split_cfg = config["splits"]
    splits_df = create_stratified_splits(
        reference_csv=DEFAULT_REFERENCE_CSV,
        train_ratio=float(split_cfg["train"]),
        val_ratio=float(split_cfg["val"]),
        test_ratio=float(split_cfg["test"]),
        seed=int(config["seed"]),
    )

    DEFAULT_OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(DEFAULT_OUTPUT_CSV, index=False)

    total = len(splits_df)
    print(f"Felosztás elmentve: {DEFAULT_OUTPUT_CSV} (összesen {total} rekord)")
    for split_name in ("train", "val", "test"):
        subset = splits_df.loc[splits_df["split"] == split_name]
        counts = subset["label"].value_counts().sort_index()
        class_summary = ", ".join(
            f"{label}: {count} ({count / len(subset) * 100:.1f}%)"
            for label, count in counts.items()
        )
        split_pct = len(subset) / total * 100
        print(f"  {split_name:<5} | n={len(subset):4d} ({split_pct:5.1f}%) | {class_summary}")


if __name__ == "__main__":
    main()
