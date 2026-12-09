"""Rétegzett, felvétel-szintű train/val/test felosztás generálása."""

import math
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def create_stratified_splits(
    reference_csv: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Rétegzett felosztást készít felvétel-szinten (`record_id`) a címkefájlból.

    A felosztás két lépésben történik (`sklearn.model_selection.train_test_split`
    + `stratify`), hogy ablakozás után se léphessen fel adatszivárgás (data leakage).

    Args:
        reference_csv: A fejléc nélküli `REFERENCE-v3.csv` útvonala (`record_id,label`).
        train_ratio: A tanító halmaz aránya (0 < train_ratio < 1).
        val_ratio: A validációs halmaz aránya (0 < val_ratio < 1).
        test_ratio: A teszt halmaz aránya (0 < test_ratio < 1).
        seed: Reprodukálhatóságot biztosító véletlenszám-mag.

    Returns:
        `pd.DataFrame` pontosan `["record_id", "label", "split"]` oszlopokkal,
        ahol a `split` értéke `"train"`, `"val"` vagy `"test"`.

    Raises:
        FileNotFoundError: Ha a `reference_csv` nem létezik.
        ValueError: Ha az arányok érvénytelenek (nem pozitívak vagy összegük nem 1.0),
            vagy a bemeneti fájl duplikált `record_id`-kat tartalmaz.
    """
    reference_path = Path(reference_csv)
    if not reference_path.is_file():
        raise FileNotFoundError(f"A címkefájl nem található: {reference_path}")

    ratios = (train_ratio, val_ratio, test_ratio)
    if not all(r > 0 for r in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise ValueError(
            "Az arányoknak pozitívnak kell lenniük és összegüknek 1.0-nak kell lennie "
            f"(kapott: train={train_ratio}, val={val_ratio}, test={test_ratio})."
        )

    df = pd.read_csv(reference_path, header=None, names=["record_id", "label"], dtype=str)
    if df.empty:
        raise ValueError(f"A címkefájl üres: {reference_path}")
    if df["record_id"].duplicated().any():
        raise ValueError("A bemeneti címkefájl duplikált record_id értékeket tartalmaz.")

    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["label"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio / temp_ratio,
        stratify=temp_df["label"],
        random_state=seed,
    )

    result = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    result = result.sort_values("record_id").reset_index(drop=True)
    return result[["record_id", "label", "split"]]
