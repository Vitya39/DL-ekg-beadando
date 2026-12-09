"""Tiszta 1D EKG-jelfeldolgozási függvények (resampling, szűrés, normalizálás, ablakozás)."""

from fractions import Fraction
from typing import Literal

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


def _validate_1d_signal(signal: np.ndarray) -> np.ndarray:
    """Ellenőrzi, hogy a bemeneti jel nem üres 1D tömb-e."""
    arr = np.asarray(signal)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"A bemeneti jelnek nem üres 1D tömbnek kell lennie (kapott alak: {arr.shape})."
        )
    return arr


def resample_signal(
    signal: np.ndarray,
    orig_fs: float,
    target_fs: float = 300.0,
) -> np.ndarray:
    """Újramintavételezi az 1D EKG-jelet `orig_fs`-ről `target_fs`-re (`resample_poly`).

    Args:
        signal: 1D bemeneti EKG-jel (`float32`/`float64`).
        orig_fs: Eredeti mintavételezési frekvencia (Hz, > 0).
        target_fs: Cél mintavételezési frekvencia (Hz, > 0).

    Returns:
        1D `np.float32` jel a `target_fs` frekvencián.

    Raises:
        ValueError: Ha a jel nem 1D, üres, vagy valamelyik frekvencia <= 0.
    """
    arr = _validate_1d_signal(signal)
    if orig_fs <= 0 or target_fs <= 0:
        raise ValueError("Az orig_fs és target_fs értékeknek pozitívnak kell lenniük.")

    if orig_fs == target_fs:
        return arr.astype(np.float32, copy=True)

    ratio = Fraction(target_fs / orig_fs).limit_denominator(1000)
    resampled = resample_poly(arr.astype(np.float64, copy=False), ratio.numerator, ratio.denominator)
    return np.asarray(resampled, dtype=np.float32)


def bandpass_filter(
    signal: np.ndarray,
    fs: float = 300.0,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Fázistorzítás nélküli Butterworth sáváteresztő szűrést alkalmaz (`sosfiltfilt`).

    Args:
        signal: 1D bemeneti EKG-jel.
        fs: Mintavételezési frekvencia (Hz).
        lowcut: Alsó határfrekvencia (Hz, alapvonal-vándorlás ellen).
        highcut: Felső határfrekvencia (Hz, nagyfrekvenciás/izomzaj ellen).
        order: Butterworth szűrő rendje (> 0).

    Returns:
        1D szűrt `np.float32` jel az eredetivel azonos hosszban.

    Raises:
        ValueError: Ha a jel nem 1D/üres, `order <= 0`, vagy nem teljesül a
            `0 < lowcut < highcut < fs / 2` Nyquist-feltétel.
    """
    arr = _validate_1d_signal(signal)
    if order <= 0:
        raise ValueError("A szűrő rendjének (order) pozitívnak kell lennie.")
    nyquist = fs / 2.0
    if fs <= 0 or not (0.0 < lowcut < highcut < nyquist):
        raise ValueError(
            "Érvénytelen határfrekvenciák: 0 < lowcut < highcut < fs / 2 feltétel szükséges."
        )

    sos = butter(order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, arr.astype(np.float64, copy=False))
    return np.asarray(filtered, dtype=np.float32)


def normalize_signal(
    signal: np.ndarray,
    method: Literal["robust", "zscore"] = "robust",
    eps: float = 1e-6,
    clip_value: float | None = 10.0,
) -> np.ndarray:
    """Normalizálja az 1D EKG-jelet robusztus (medián/IQR) vagy z-score módszerrel.

    Biztonságosan kezeli a közel lapos jeleket (`IQR == 0` vagy `std == 0`),
    soha nem ad vissza `NaN` vagy `Inf` értékeket.

    Args:
        signal: 1D bemeneti EKG-jel.
        method: `"robust"` (`(x - median) / (IQR + eps)`) vagy
            `"zscore"` (`(x - mean) / (std + eps)`).
        eps: Numerikus stabilitási konstans (> 0).
        clip_value: Opcionális szimmetrikus vágási határ `[-clip_value, clip_value]`.
            `None` esetén nincs clipping.

    Returns:
        1D normalizált `np.float32` jel.

    Raises:
        ValueError: Ha a jel nem 1D/üres, `method` ismeretlen, `eps <= 0`,
            vagy `clip_value` nem pozitív.
    """
    arr = _validate_1d_signal(signal)
    if eps <= 0:
        raise ValueError("Az eps értékének pozitívnak kell lennie.")
    if clip_value is not None and clip_value <= 0:
        raise ValueError("A clip_value értékének pozitívnak vagy None-nak kell lennie.")

    x = arr.astype(np.float64, copy=False)
    if method == "robust":
        center = float(np.median(x))
        q25, q75 = np.percentile(x, [25.0, 75.0])
        scale = float(q75 - q25)
    elif method == "zscore":
        center = float(np.mean(x))
        scale = float(np.std(x))
    else:
        raise ValueError(f"Ismeretlen normalizálási mód: {method!r}. Várt: 'robust' vagy 'zscore'.")

    norm = (x - center) / (scale + eps)
    if clip_value is not None:
        norm = np.clip(norm, -clip_value, clip_value)
    return norm.astype(np.float32)


def extract_window(
    signal: np.ndarray,
    window_samples: int = 2700,
    mode: Literal["random", "center"] = "random",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Fix hosszúságú ablakot vág ki a jelből (`random` vagy `center` módban).

    Ha a jel rövidebb `window_samples`-nél, biztonságosan feltölti (padding) a kívánt hosszra.

    Args:
        signal: 1D bemeneti EKG-jel.
        window_samples: Cél ablakméret mintákban (> 0).
        mode: `"random"` (tanításhoz) vagy `"center"` (determinisztikus kiértékeléshez).
        rng: Opcionális `np.random.Generator` a reprodukálható véletlen kivágáshoz.

    Returns:
        1D `np.float32` ablak pontosan `(window_samples,)` alakkal.

    Raises:
        ValueError: Ha a jel nem 1D/üres, `window_samples <= 0`, vagy `mode` érvénytelen.
    """
    arr = _validate_1d_signal(signal).astype(np.float32, copy=False)
    if window_samples <= 0:
        raise ValueError("A window_samples értékének pozitívnak kell lennie.")
    if mode not in ("random", "center"):
        raise ValueError(f"Érvénytelen mode: {mode!r}. Várt: 'random' vagy 'center'.")

    length = len(arr)
    if length < window_samples:
        padded = np.zeros(window_samples, dtype=np.float32)
        padded[:length] = arr
        return padded

    if mode == "center":
        start = (length - window_samples) // 2
    else:
        generator = rng if rng is not None else np.random.default_rng()
        start = int(generator.integers(0, length - window_samples + 1))

    return arr[start : start + window_samples].copy()


def extract_sliding_windows(
    signal: np.ndarray,
    window_samples: int = 2700,
    stride_samples: int = 1350,
) -> np.ndarray:
    """Átfedő csúszó ablakokat képez felvétel-szintű kiértékeléshez.

    Ha a jel rövidebb `window_samples`-nél, egyetlen pad-elt ablakot ad vissza
    `(1, window_samples)` alakban.

    Args:
        signal: 1D bemeneti EKG-jel.
        window_samples: Egy ablak hossza mintákban (> 0).
        stride_samples: Lépésköz mintákban (> 0).

    Returns:
        2D `np.float32` tömb `(num_windows, window_samples)` alakban.

    Raises:
        ValueError: Ha a jel nem 1D/üres, vagy `window_samples <= 0` / `stride_samples <= 0`.
    """
    arr = _validate_1d_signal(signal).astype(np.float32, copy=False)
    if window_samples <= 0 or stride_samples <= 0:
        raise ValueError("A window_samples és stride_samples értékeknek pozitívnak kell lenniük.")

    length = len(arr)
    if length <= window_samples:
        return extract_window(arr, window_samples=window_samples, mode="center")[np.newaxis, :]

    starts = list(range(0, length - window_samples + 1, stride_samples))
    if starts[-1] + window_samples < length:
        starts.append(length - window_samples)

    return np.stack([arr[start : start + window_samples] for start in starts], axis=0)


def preprocess_signal(
    signal: np.ndarray,
    orig_fs: float,
    target_fs: float = 300.0,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    filter_order: int = 4,
    norm_method: Literal["robust", "zscore"] = "robust",
    norm_eps: float = 1e-6,
    clip_value: float | None = 10.0,
) -> np.ndarray:
    """Összefogó EKG előfeldolgozási pipeline: resampling -> bandpass -> normalizálás.

    Args:
        signal: 1D nyers EKG-jel.
        orig_fs: Eredeti mintavételezési frekvencia (Hz).
        target_fs: Cél mintavételezési frekvencia (Hz).
        lowcut: Sáváteresztő szűrő alsó határfrekvenciája (Hz).
        highcut: Sáváteresztő szűrő felső határfrekvenciája (Hz).
        filter_order: Butterworth szűrő rendje.
        norm_method: Normalizálási mód (`"robust"` vagy `"zscore"`).
        norm_eps: Numerikus stabilitási konstans a normalizáláshoz.
        clip_value: Opcionális clipping határ.

    Returns:
        1D előfeldolgozott `np.float32` EKG-jel.
    """
    resampled = resample_signal(signal, orig_fs=orig_fs, target_fs=target_fs)
    filtered = bandpass_filter(
        resampled,
        fs=target_fs,
        lowcut=lowcut,
        highcut=highcut,
        order=filter_order,
    )
    return normalize_signal(
        filtered,
        method=norm_method,
        eps=norm_eps,
        clip_value=clip_value,
    )
