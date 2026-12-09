"""Unit tesztek a PhysioNet rekordbetöltőhöz és a PyTorch Datasethez."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ecg_project.data.dataset import PhysioNetEcgDataset
from ecg_project.data.physionet import IDX_TO_LABEL, LABEL_TO_IDX, load_physionet_record
from ecg_project.preprocessing.augment import EcgAugmenter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_TRAINING_DIR = PROJECT_ROOT / "data" / "raw" / "training2017"
REFERENCE_V3_CSV = PROJECT_ROOT / "data" / "raw" / "REFERENCE-v3.csv"


@pytest.fixture()
def sample_splits_csv(tmp_path: Path) -> Path:
    """Kis méretű, valós rekordokra mutató ideiglenes `splits.csv` teszteléshez."""
    assert REFERENCE_V3_CSV.exists(), f"Hiányzó címkefájl: {REFERENCE_V3_CSV}"
    ref = pd.read_csv(REFERENCE_V3_CSV, header=None, names=["record_id", "label"]).head(12)
    ref["split"] = ["train"] * 4 + ["val"] * 4 + ["test"] * 4
    splits_path = tmp_path / "splits.csv"
    ref.to_csv(splits_path, index=False)
    return splits_path


def test_label_mappings_are_consistent() -> None:
    """A `LABEL_TO_IDX` és `IDX_TO_LABEL` leképezések pontosak és kölcsönösen egyértelműek."""
    assert LABEL_TO_IDX == {"N": 0, "O": 1, "A": 2, "~": 3}
    assert IDX_TO_LABEL == {0: "N", 1: "O", 2: "A", 3: "~"}


def test_load_physionet_record_real_file() -> None:
    """Valós PhysioNet 2017 rekord betöltése `float32` 1D tömbként és `300.0` Hz-cel."""
    record_base = RAW_TRAINING_DIR / "A00001"
    signal, fs = load_physionet_record(record_base)

    assert isinstance(signal, np.ndarray)
    assert signal.ndim == 1
    assert signal.dtype == np.float32
    assert len(signal) >= 2700
    assert np.all(np.isfinite(signal))
    assert fs == pytest.approx(300.0)

    # Kiterjesztéssel megadott Path esetén is azonos eredményt kell adnia
    signal_hea, fs_hea = load_physionet_record(record_base.with_suffix(".hea"))
    np.testing.assert_array_equal(signal, signal_hea)
    assert fs_hea == fs


def test_load_physionet_record_missing_raises(tmp_path: Path) -> None:
    """Hiányzó rekord esetén FileNotFoundError dobódik."""
    with pytest.raises(FileNotFoundError):
        load_physionet_record(tmp_path / "A99999")


def test_dataset_train_shape_and_dtypes(sample_splits_csv: Path) -> None:
    """Train módban a dataset `(1, 2700)` `float32` jelet és skalár `int64` címkét ad."""
    dataset = PhysioNetEcgDataset(
        splits_csv=sample_splits_csv,
        raw_dir=RAW_TRAINING_DIR,
        split="train",
        window_samples=2700,
        seed=42,
    )
    assert len(dataset) == 4

    signal_tensor, label_tensor = dataset[0]
    assert isinstance(signal_tensor, torch.Tensor)
    assert isinstance(label_tensor, torch.Tensor)
    assert signal_tensor.shape == (1, 2700)
    assert signal_tensor.dtype == torch.float32
    assert torch.isfinite(signal_tensor).all()
    assert label_tensor.dtype == torch.int64
    assert label_tensor.ndim == 0
    assert int(label_tensor.item()) in IDX_TO_LABEL


def test_dataset_val_center_and_test_sliding_shapes(sample_splits_csv: Path) -> None:
    """Val (`center`) `[1, 2700]`, test (`sliding`) pedig `[W, 1, 2700]` tenzort ad vissza."""
    val_ds = PhysioNetEcgDataset(
        splits_csv=sample_splits_csv,
        raw_dir=RAW_TRAINING_DIR,
        split="val",
        window_samples=2700,
        eval_mode="center",
    )
    val_signal, val_label = val_ds[0]
    assert val_signal.shape == (1, 2700)
    assert val_signal.dtype == torch.float32
    assert val_label.dtype == torch.int64

    test_ds = PhysioNetEcgDataset(
        splits_csv=sample_splits_csv,
        raw_dir=RAW_TRAINING_DIR,
        split="test",
        window_samples=2700,
        stride_samples=1350,
        eval_mode="sliding",
    )
    test_signal, test_label = test_ds[0]
    assert test_signal.ndim == 3
    assert test_signal.shape[0] >= 1
    assert test_signal.shape[1:] == (1, 2700)
    assert test_signal.dtype == torch.float32
    assert torch.isfinite(test_signal).all()
    assert test_label.dtype == torch.int64


@pytest.mark.parametrize("split_name", ["val", "test"])
def test_dataset_never_augments_val_or_test(sample_splits_csv: Path, split_name: str) -> None:
    """`val` és `test` módban az átadott augmenter sem futhat le."""
    inverter = EcgAugmenter(
        invert_prob=1.0,
        noise_std=0.0,
        scale_range=(1.0, 1.0),
        rng=np.random.default_rng(0),
    )
    ds_no_aug = PhysioNetEcgDataset(
        splits_csv=sample_splits_csv,
        raw_dir=RAW_TRAINING_DIR,
        split=split_name,  # type: ignore[arg-type]
        window_samples=2700,
        eval_mode="center",
        augmenter=None,
    )
    ds_with_aug = PhysioNetEcgDataset(
        splits_csv=sample_splits_csv,
        raw_dir=RAW_TRAINING_DIR,
        split=split_name,  # type: ignore[arg-type]
        window_samples=2700,
        eval_mode="center",
        augmenter=inverter,
    )

    sig_clean, lbl_clean = ds_no_aug[0]
    sig_aug, lbl_aug = ds_with_aug[0]
    assert torch.equal(sig_clean, sig_aug)
    assert torch.equal(lbl_clean, lbl_aug)


def test_dataset_train_applies_augmenter(sample_splits_csv: Path) -> None:
    """`train` módban az átadott augmenter ténylegesen alkalmazásra kerül."""
    inverter = EcgAugmenter(
        invert_prob=1.0,
        noise_std=0.0,
        scale_range=(1.0, 1.0),
        rng=np.random.default_rng(0),
    )
    ds_clean = PhysioNetEcgDataset(
        splits_csv=sample_splits_csv,
        raw_dir=RAW_TRAINING_DIR,
        split="train",
        window_samples=2700,
        augmenter=None,
        seed=42,
    )
    ds_inverted = PhysioNetEcgDataset(
        splits_csv=sample_splits_csv,
        raw_dir=RAW_TRAINING_DIR,
        split="train",
        window_samples=2700,
        augmenter=inverter,
        seed=42,
    )

    sig_clean, _ = ds_clean[0]
    sig_inverted, _ = ds_inverted[0]
    assert torch.allclose(sig_inverted, -sig_clean, atol=1e-6)


def test_dataset_invalid_arguments_raise(sample_splits_csv: Path) -> None:
    """Érvénytelen `split` vagy `eval_mode` esetén ValueError dobódik."""
    with pytest.raises(ValueError):
        PhysioNetEcgDataset(
            splits_csv=sample_splits_csv,
            raw_dir=RAW_TRAINING_DIR,
            split="unknown",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError):
        PhysioNetEcgDataset(
            splits_csv=sample_splits_csv,
            raw_dir=RAW_TRAINING_DIR,
            split="val",
            eval_mode="invalid",  # type: ignore[arg-type]
        )
