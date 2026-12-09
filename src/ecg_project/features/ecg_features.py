"""Kézzel kinyert időtartományi és ritmusjellemzők 1D EKG-jelekből."""

import numpy as np
from scipy.signal import find_peaks

FEATURE_NAMES: list[str] = [
    "mean",
    "std",
    "min",
    "max",
    "p10",
    "p25",
    "p50",
    "p75",
    "p90",
    "iqr",
    "rms",
    "zero_crossing_rate",
    "peak_rate_hz",
    "rr_mean",
    "rr_std",
    "rr_cv",
    "rr_min",
    "rr_max",
    "rmssd",
]


def extract_ecg_features(signal: np.ndarray, fs: float = 300.0) -> np.ndarray:
    """Kinyeri az alapvető jelstatisztikai és RR-ritmus jellemzőket egy 1D EKG-jelből.

    A csúcsdetektálás az `abs(signal)` jelen fut, így polaritás-megfordításra invariáns.
    Lapos vagy rövid jelek esetén biztonságosan `0.0` értéket ad az RR-jellemzőkre, és
    soha nem ad vissza `NaN` vagy `Inf` értéket.

    Args:
        signal: 1D EKG-jel tömb.
        fs: Mintavételezési frekvencia (Hz, > 0).

    Returns:
        1D `np.float32` jellemzővektor `len(FEATURE_NAMES)` hosszban.

    Raises:
        ValueError: Ha a jel nem 1D, üres, vagy `fs <= 0`.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"A bemeneti jelnek nem üres 1D tömbnek kell lennie (kapott alak: {arr.shape})."
        )
    if fs <= 0:
        raise ValueError("A mintavételezési frekvenciának (fs) pozitívnak kell lennie.")

    x = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    mean_val = float(np.mean(x))
    std_val = float(np.std(x))
    min_val = float(np.min(x))
    max_val = float(np.max(x))
    p10, p25, p50, p75, p90 = (float(v) for v in np.percentile(x, [10, 25, 50, 75, 90]))
    iqr_val = p75 - p25
    rms_val = float(np.sqrt(np.mean(x * x)))
    zcr_val = float(np.mean(np.diff(x < 0.0))) if x.size > 1 else 0.0

    if std_val > 1e-6:
        min_distance = max(1, int(0.25 * fs))
        peaks, _ = find_peaks(np.abs(x), distance=min_distance, prominence=std_val)
    else:
        peaks = np.empty(0, dtype=int)

    duration_sec = x.size / fs
    peak_rate_hz = float(len(peaks) / duration_sec) if duration_sec > 0 else 0.0

    if len(peaks) >= 2:
        rr = np.diff(peaks) / fs
        rr_mean = float(np.mean(rr))
        rr_std = float(np.std(rr))
        rr_cv = float(rr_std / rr_mean) if rr_mean > 0 else 0.0
        rr_min = float(np.min(rr))
        rr_max = float(np.max(rr))
        rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) >= 2 else 0.0
    else:
        rr_mean = 0.0
        rr_std = 0.0
        rr_cv = 0.0
        rr_min = 0.0
        rr_max = 0.0
        rmssd = 0.0

    features = np.array(
        [
            mean_val,
            std_val,
            min_val,
            max_val,
            p10,
            p25,
            p50,
            p75,
            p90,
            iqr_val,
            rms_val,
            zcr_val,
            peak_rate_hz,
            rr_mean,
            rr_std,
            rr_cv,
            rr_min,
            rr_max,
            rmssd,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
