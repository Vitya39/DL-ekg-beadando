"""PyTorch Dataset implementáció a PhysioNet 2017 EKG felvételekhez."""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ecg_project.data.physionet import LABEL_TO_IDX, load_physionet_record
from ecg_project.preprocessing.augment import EcgAugmenter
from ecg_project.preprocessing.signal import (
    extract_sliding_windows,
    extract_window,
    preprocess_signal,
)

VALID_SPLITS = ("train", "val", "test")
VALID_EVAL_MODES = ("center", "sliding")


class PhysioNetEcgDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset a PhysioNet 2017 felosztásaihoz (`train` / `val` / `test`).

    Viselkedés halmazonként:
        - `split == "train"`: véletlen ablak (`[1, window_samples]`) + opcionális `augmenter`.
        - `split in ("val", "test")`:
            - `eval_mode == "center"`: középső fix ablak (`[1, window_samples]`),
            - `eval_mode == "sliding"`: csúszó ablakok (`[W, 1, window_samples]`).
            - `augmenter` **soha nem fut** `val`/`test` módban, akkor sem, ha át lett adva!
    """

    def __init__(
        self,
        splits_csv: Path,
        raw_dir: Path,
        split: Literal["train", "val", "test"],
        *,
        target_fs: float = 300.0,
        lowcut: float = 0.5,
        highcut: float = 40.0,
        filter_order: int = 4,
        norm_method: Literal["robust", "zscore"] = "robust",
        norm_eps: float = 1e-6,
        clip_value: float | None = 10.0,
        window_samples: int = 2700,
        stride_samples: int = 1350,
        augmenter: EcgAugmenter | None = None,
        eval_mode: Literal["center", "sliding"] = "center",
        seed: int | None = None,
    ) -> None:
        """Inicializálja a datasetet a megadott felosztásra szűrve.

        Args:
            splits_csv: A `data/processed/splits.csv` útvonala (`record_id,label,split`).
            raw_dir: A nyers WFDB rekordokat tartalmazó könyvtár (`data/raw/training2017`).
            split: A betöltendő részhalmaz (`"train"`, `"val"` vagy `"test"`).
            target_fs: Cél mintavételezési frekvencia (Hz).
            lowcut: Sáváteresztő szűrő alsó határfrekvenciája (Hz).
            highcut: Sáváteresztő szűrő felső határfrekvenciája (Hz).
            filter_order: Butterworth szűrő rendje.
            norm_method: Normalizálási módszer (`"robust"` vagy `"zscore"`).
            norm_eps: Numerikus stabilitási konstans.
            clip_value: Opcionális clipping érték.
            window_samples: Ablakméret mintákban (pl. 2700 @ 300 Hz).
            stride_samples: Lépésköz csúszó ablakos kiértékeléshez (pl. 1350).
            augmenter: Opcionális `EcgAugmenter` (kizárólag `split == "train"` esetén aktív).
            eval_mode: Kiértékelési mód `val`/`test` esetén (`"center"` vagy `"sliding"`).
            seed: Opcionális véletlenszám-mag a determinisztikus ablakozáshoz.

        Raises:
            FileNotFoundError: Ha a `splits_csv` vagy a `raw_dir` nem létezik.
            ValueError: Ha `split` vagy `eval_mode` érvénytelen, vagy a kiválasztott
                felosztás üres.
        """
        splits_path = Path(splits_csv)
        raw_path = Path(raw_dir)
        if not splits_path.is_file():
            raise FileNotFoundError(f"A splits CSV fájl nem található: {splits_path}")
        if not raw_path.is_dir():
            raise FileNotFoundError(f"A nyers adatok könyvtára nem található: {raw_path}")
        if split not in VALID_SPLITS:
            raise ValueError(f"Érvénytelen split: {split!r}. Várt: {VALID_SPLITS}.")
        if eval_mode not in VALID_EVAL_MODES:
            raise ValueError(f"Érvénytelen eval_mode: {eval_mode!r}. Várt: {VALID_EVAL_MODES}.")

        splits_df = pd.read_csv(splits_path)
        subset = splits_df.loc[splits_df["split"] == split, ["record_id", "label"]]
        if subset.empty:
            raise ValueError(f"A(z) {split!r} felosztás üres: {splits_path}")

        self.raw_dir = raw_path
        self.split = split
        self.target_fs = target_fs
        self.lowcut = lowcut
        self.highcut = highcut
        self.filter_order = filter_order
        self.norm_method = norm_method
        self.norm_eps = norm_eps
        self.clip_value = clip_value
        self.window_samples = window_samples
        self.stride_samples = stride_samples
        self.augmenter = augmenter if split == "train" else None
        self.eval_mode = eval_mode
        self.rng = np.random.default_rng(seed)
        self._records: list[tuple[str, str]] = list(
            zip(subset["record_id"].astype(str), subset["label"].astype(str), strict=True)
        )

    def __len__(self) -> int:
        """Visszaadja a kiválasztott felosztás rekordjainak számát."""
        return len(self._records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Betölti, előfeldolgozza és tenzorrá alakítja az `index`-edik rekordot.

        Args:
            index: Rekord indexe a kiválasztott felosztáson belül.

        Returns:
            `(signal_tensor, label_tensor)` pár:
            - `signal_tensor`: `torch.float32`, alakja `[1, L]` (`train` / `center`)
              vagy `[W, 1, L]` (`sliding`).
            - `label_tensor`: skalár `torch.int64` (`LABEL_TO_IDX` alapján).
        """
        record_id, label = self._records[index]
        signal, fs = load_physionet_record(self.raw_dir / record_id)
        processed = preprocess_signal(
            signal,
            orig_fs=fs,
            target_fs=self.target_fs,
            lowcut=self.lowcut,
            highcut=self.highcut,
            filter_order=self.filter_order,
            norm_method=self.norm_method,
            norm_eps=self.norm_eps,
            clip_value=self.clip_value,
        )

        if self.split == "train":
            window = extract_window(
                processed,
                window_samples=self.window_samples,
                mode="random",
                rng=self.rng,
            )
            if self.augmenter is not None:
                window = self.augmenter(window)
            signal_tensor = torch.from_numpy(window[None, :].copy()).to(torch.float32)
        elif self.eval_mode == "center":
            window = extract_window(
                processed,
                window_samples=self.window_samples,
                mode="center",
            )
            signal_tensor = torch.from_numpy(window[None, :].copy()).to(torch.float32)
        else:
            windows = extract_sliding_windows(
                processed,
                window_samples=self.window_samples,
                stride_samples=self.stride_samples,
            )
            signal_tensor = torch.from_numpy(windows[:, None, :].copy()).to(torch.float32)

        label_tensor = torch.tensor(LABEL_TO_IDX[label], dtype=torch.int64)
        return signal_tensor, label_tensor
