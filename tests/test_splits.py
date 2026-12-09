"""Unit tesztek a rétegzett, felvétel-szintű felosztáshoz (`src/ecg_project/splits/split.py`)."""

from pathlib import Path

import pandas as pd
import pytest

from ecg_project.splits.split import create_stratified_splits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_V3_CSV = PROJECT_ROOT / "data" / "raw" / "REFERENCE-v3.csv"


@pytest.fixture(scope="module")
def default_splits() -> pd.DataFrame:
    """Alapértelmezett 70/15/15 rétegzett felosztás a teljes PhysioNet 2017 címkefájlon."""
    assert REFERENCE_V3_CSV.exists(), f"Hiányzó címkefájl: {REFERENCE_V3_CSV}"
    return create_stratified_splits(
        reference_csv=REFERENCE_V3_CSV,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )


def test_total_record_count_and_schema(default_splits: pd.DataFrame) -> None:
    """A felosztás tartalmazza mind a 8 528 egyedi rekordot és a várt oszlopokat."""
    assert list(default_splits.columns) == ["record_id", "label", "split"]
    assert len(default_splits) == 8528
    assert default_splits["record_id"].nunique() == 8528
    assert set(default_splits["split"].unique()) == {"train", "val", "test"}
    assert set(default_splits["label"].unique()) == {"N", "O", "A", "~"}


def test_zero_overlap_between_splits_no_data_leakage(default_splits: pd.DataFrame) -> None:
    """Egyetlen `record_id` sem szerepelhet egynél több halmazban (szivárgásmentesség)."""
    train_ids = set(default_splits.loc[default_splits["split"] == "train", "record_id"])
    val_ids = set(default_splits.loc[default_splits["split"] == "val", "record_id"])
    test_ids = set(default_splits.loc[default_splits["split"] == "test", "record_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == 8528


def test_split_ratios_match_requested_proportions(default_splits: pd.DataFrame) -> None:
    """A halmazok méretaránya megfelel a 70% / 15% / 15% elvárásnak."""
    ratios = default_splits["split"].value_counts(normalize=True)
    assert ratios["train"] == pytest.approx(0.70, abs=0.005)
    assert ratios["val"] == pytest.approx(0.15, abs=0.005)
    assert ratios["test"] == pytest.approx(0.15, abs=0.005)


def test_stratified_class_proportions_preserved(default_splits: pd.DataFrame) -> None:
    """Minden osztály aránya megőrződik a train, val és test halmazokban."""
    overall = default_splits["label"].value_counts(normalize=True)

    for split_name in ("train", "val", "test"):
        subset = default_splits.loc[default_splits["split"] == split_name]
        split_dist = subset["label"].value_counts(normalize=True)
        for label, expected_ratio in overall.items():
            assert split_dist[label] == pytest.approx(expected_ratio, abs=0.01), (
                f"Eltérő osztályarány ({label}) a '{split_name}' halmazban: "
                f"{split_dist[label]:.4f} vs {expected_ratio:.4f}"
            )


def test_reproducibility_with_fixed_seed() -> None:
    """Azonos seed azonos felosztást, eltérő seed eltérő hozzárendelést ad."""
    split_a = create_stratified_splits(REFERENCE_V3_CSV, seed=42)
    split_b = create_stratified_splits(REFERENCE_V3_CSV, seed=42)
    split_c = create_stratified_splits(REFERENCE_V3_CSV, seed=123)

    pd.testing.assert_frame_equal(
        split_a.sort_values("record_id").reset_index(drop=True),
        split_b.sort_values("record_id").reset_index(drop=True),
    )

    merged = split_a.merge(split_c, on="record_id", suffixes=("_a", "_c"))
    assert (merged["split_a"] != merged["split_c"]).any()


def test_invalid_ratios_and_missing_file_raise(tmp_path: Path) -> None:
    """Hibás arányok esetén ValueError, hiányzó fájl esetén FileNotFoundError dobódik."""
    with pytest.raises(FileNotFoundError):
        create_stratified_splits(tmp_path / "nem_letezik.csv")

    with pytest.raises(ValueError):
        create_stratified_splits(
            REFERENCE_V3_CSV,
            train_ratio=0.50,
            val_ratio=0.20,
            test_ratio=0.20,
        )

    with pytest.raises(ValueError):
        create_stratified_splits(
            REFERENCE_V3_CSV,
            train_ratio=0.80,
            val_ratio=-0.10,
            test_ratio=0.30,
        )
