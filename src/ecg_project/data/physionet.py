"""PhysioNet/CinC Challenge 2017 rekordbetöltő és osztályleképezés."""

from pathlib import Path

import numpy as np
import wfdb

LABEL_TO_IDX: dict[str, int] = {
    "N": 0,
    "O": 1,
    "A": 2,
    "~": 3,
}

IDX_TO_LABEL: dict[int, str] = {idx: label for label, idx in LABEL_TO_IDX.items()}


def load_physionet_record(record_path: Path) -> tuple[np.ndarray, float]:
    """Betölt egy egyvezetékes PhysioNet 2017 WFDB felvételt.

    A `wfdb` 6.x API-ját (`wfdb.read_record(..., layout="uniform")`) használja.
    Elfogadja a kiterjesztés nélküli alapútvonalat (pl. `.../A00001`), illetve
    opcionálisan `.mat`/`.hea` kiterjesztéssel megadott `Path`-t is.

    Args:
        record_path: A rekord útvonala (kiterjesztés nélkül vagy `.mat`/`.hea` végződéssel).

    Returns:
        `(signal, fs)` pár, ahol `signal` 1D `np.float32` tömb, `fs` pedig `float`
        mintavételezési frekvencia (Hz).

    Raises:
        FileNotFoundError: Ha a rekord `.hea` vagy `.mat` fájlja nem található.
    """
    base_path = Path(record_path)
    if base_path.suffix.lower() in {".mat", ".hea"}:
        base_path = base_path.with_suffix("")

    hea_path = base_path.with_suffix(".hea")
    mat_path = base_path.with_suffix(".mat")
    if not hea_path.is_file():
        raise FileNotFoundError(f"Hiányzó WFDB fejlécfájl: {hea_path}")
    if not mat_path.is_file():
        raise FileNotFoundError(f"Hiányzó WFDB adatfájl: {mat_path}")

    record = wfdb.read_record(base_path, layout="uniform")
    values = record.signals.values
    signal = np.asarray(values[:, 0] if values.ndim == 2 else values, dtype=np.float32)
    return signal, float(record.metadata.fs)
