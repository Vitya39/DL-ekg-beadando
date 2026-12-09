"""Unit tesztek a jelfeldolgozáshoz és az augmentációhoz."""

import numpy as np
import pytest

from ecg_project.preprocessing.augment import EcgAugmenter
from ecg_project.preprocessing.signal import (
    bandpass_filter,
    extract_sliding_windows,
    extract_window,
    normalize_signal,
    preprocess_signal,
    resample_signal,
)


def test_resample_signal_512_to_300_hz() -> None:
    """512 Hz -> 300 Hz újramintavételezés elvárt hosszt, 1D alakot és float32 típust ad."""
    orig_fs = 512.0
    target_fs = 300.0
    duration_sec = 10.0
    t = np.arange(int(orig_fs * duration_sec)) / orig_fs
    signal = np.sin(2.0 * np.pi * 5.0 * t).astype(np.float64)

    resampled = resample_signal(signal, orig_fs=orig_fs, target_fs=target_fs)

    expected_len = round(len(signal) * target_fs / orig_fs)
    assert resampled.ndim == 1
    assert resampled.dtype == np.float32
    assert abs(len(resampled) - expected_len) <= 1
    assert np.all(np.isfinite(resampled))


def test_resample_signal_same_fs_preserves_values() -> None:
    """Azonos mintavételezési frekvencia esetén a jel tartalma változatlan marad."""
    signal = np.linspace(-1.0, 1.0, 300, dtype=np.float32)
    resampled = resample_signal(signal, orig_fs=300.0, target_fs=300.0)
    assert resampled.dtype == np.float32
    np.testing.assert_allclose(resampled, signal, atol=1e-6)


def test_resample_signal_invalid_inputs() -> None:
    """Érvénytelen bemenetek (üres, 2D, nem pozitív fs) ValueError-t dobnak."""
    with pytest.raises(ValueError):
        resample_signal(np.array([], dtype=np.float32), orig_fs=300.0, target_fs=300.0)
    with pytest.raises(ValueError):
        resample_signal(np.zeros((2, 100), dtype=np.float32), orig_fs=300.0, target_fs=300.0)
    with pytest.raises(ValueError):
        resample_signal(np.ones(100, dtype=np.float32), orig_fs=0.0, target_fs=300.0)
    with pytest.raises(ValueError):
        resample_signal(np.ones(100, dtype=np.float32), orig_fs=300.0, target_fs=-10.0)


def test_bandpass_filter_attenuates_out_of_band_noise() -> None:
    """A 0.5–40 Hz sáváteresztő szűrő megőrzi a 10 Hz-es jelet és elnyomja a 0.1/100 Hz zajt."""
    fs = 300.0
    t = np.arange(3000) / fs  # 10 s
    clean_10hz = np.sin(2.0 * np.pi * 10.0 * t)
    drift_01hz = 2.0 * np.sin(2.0 * np.pi * 0.1 * t)
    noise_100hz = 1.5 * np.sin(2.0 * np.pi * 100.0 * t)
    composite = (clean_10hz + drift_01hz + noise_100hz).astype(np.float32)

    filtered = bandpass_filter(composite, fs=fs, lowcut=0.5, highcut=40.0, order=4)

    assert filtered.shape == composite.shape
    assert filtered.dtype == np.float32
    assert np.all(np.isfinite(filtered))

    # A szélhatások kizárásával a középső szakasznak erősen korrelálnia kell a tiszta 10 Hz jellel
    mid = slice(300, -300)
    corr = float(np.corrcoef(filtered[mid], clean_10hz[mid])[0, 1])
    assert corr > 0.98


def test_bandpass_filter_invalid_cutoffs_raise() -> None:
    """A Nyquist-határt sértő vagy rossz sorrendű határfrekvenciák ValueError-t dobnak."""
    sig = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    with pytest.raises(ValueError):
        bandpass_filter(sig, fs=300.0, lowcut=40.0, highcut=0.5)
    with pytest.raises(ValueError):
        bandpass_filter(sig, fs=300.0, lowcut=0.5, highcut=150.0)
    with pytest.raises(ValueError):
        bandpass_filter(sig, fs=300.0, lowcut=0.0, highcut=40.0)


@pytest.mark.parametrize("method", ["robust", "zscore"])
def test_normalize_signal_outlier_spike_and_clipping(method: str) -> None:
    """Kiugró `-10.6`-os zajtüske mellett mindkét normalizálás véges és clip-elt marad."""
    rng = np.random.default_rng(42)
    signal = rng.normal(loc=0.0, scale=0.2, size=2700).astype(np.float32)
    signal[500] = -10.6

    norm = normalize_signal(signal, method=method, eps=1e-6, clip_value=10.0)

    assert norm.shape == signal.shape
    assert norm.dtype == np.float32
    assert np.all(np.isfinite(norm))
    assert float(norm.min()) >= -10.0
    assert float(norm.max()) <= 10.0


def test_normalize_robust_resists_outlier_spike() -> None:
    """A robust normalizálás medián/IQR alapú, így a `-10.6`-os tüske nem torzítja a jel testét."""
    rng = np.random.default_rng(7)
    clean = rng.normal(loc=0.0, scale=0.25, size=2700).astype(np.float32)
    spiked = clean.copy()
    spiked[100] = -10.6

    norm_clean = normalize_signal(clean, method="robust", eps=1e-6, clip_value=10.0)
    norm_spiked = normalize_signal(spiked, method="robust", eps=1e-6, clip_value=10.0)

    # A tüskén kívüli pontokon a robust normalizálás szinte azonos marad
    mask = np.ones(len(clean), dtype=bool)
    mask[100] = False
    np.testing.assert_allclose(norm_spiked[mask], norm_clean[mask], atol=0.05)


@pytest.mark.parametrize("method", ["robust", "zscore"])
def test_normalize_constant_flat_signal_is_safe(method: str) -> None:
    """Konstans (lapos) jel esetén (IQR == 0 / std == 0) nincs NaN/Inf, csupa 0 jön ki."""
    flat = np.full(1000, 3.14, dtype=np.float32)
    norm = normalize_signal(flat, method=method, eps=1e-6, clip_value=10.0)

    assert norm.dtype == np.float32
    assert np.all(np.isfinite(norm))
    np.testing.assert_allclose(norm, np.zeros_like(flat), atol=1e-6)


def test_normalize_unknown_method_raises() -> None:
    """Ismeretlen normalizálási mód ValueError-t dob."""
    with pytest.raises(ValueError):
        normalize_signal(np.ones(100, dtype=np.float32), method="minmax")  # type: ignore[arg-type]


def test_extract_window_center_and_random_modes() -> None:
    """A center mód determinisztikusan középről vág, a random mód seeddel reprodukálható."""
    signal = np.arange(5000, dtype=np.float32)

    center = extract_window(signal, window_samples=2700, mode="center")
    expected_start = (5000 - 2700) // 2
    assert center.shape == (2700,)
    assert center.dtype == np.float32
    np.testing.assert_array_equal(center, signal[expected_start : expected_start + 2700])

    rand_a = extract_window(signal, window_samples=2700, mode="random", rng=np.random.default_rng(42))
    rand_b = extract_window(signal, window_samples=2700, mode="random", rng=np.random.default_rng(42))
    assert rand_a.shape == (2700,)
    assert rand_a.dtype == np.float32
    np.testing.assert_array_equal(rand_a, rand_b)


def test_extract_window_pads_short_signal() -> None:
    """Ha a jel rövidebb `window_samples`-nél, biztonságosan pad-eli a cél hosszra."""
    short = np.ones(1000, dtype=np.float32)
    win = extract_window(short, window_samples=2700, mode="center")
    assert win.shape == (2700,)
    assert win.dtype == np.float32
    assert np.all(np.isfinite(win))


def test_extract_sliding_windows_shapes() -> None:
    """A csúszó ablakozás pontos 2D alakot ad vissza hosszú és rövid jelekre is."""
    sig_exact_1 = np.arange(2700, dtype=np.float32)
    w1 = extract_sliding_windows(sig_exact_1, window_samples=2700, stride_samples=1350)
    assert w1.shape == (1, 2700)
    assert w1.dtype == np.float32

    sig_exact_2 = np.arange(4050, dtype=np.float32)
    w2 = extract_sliding_windows(sig_exact_2, window_samples=2700, stride_samples=1350)
    assert w2.shape == (2, 2700)
    np.testing.assert_array_equal(w2[0], sig_exact_2[:2700])
    np.testing.assert_array_equal(w2[1], sig_exact_2[1350:4050])

    sig_30s = np.arange(9000, dtype=np.float32)
    w_30s = extract_sliding_windows(sig_30s, window_samples=2700, stride_samples=1350)
    assert w_30s.ndim == 2
    assert w_30s.shape[1] == 2700
    assert w_30s.shape[0] >= 5

    sig_short = np.ones(1000, dtype=np.float32)
    w_short = extract_sliding_windows(sig_short, window_samples=2700, stride_samples=1350)
    assert w_short.shape == (1, 2700)
    assert np.all(np.isfinite(w_short))


def test_preprocess_signal_pipeline() -> None:
    """A teljes preprocess_signal pipeline (512 Hz -> 300 Hz) véges, normalizált float32 jelet ad."""
    orig_fs = 512.0
    t = np.arange(int(orig_fs * 10)) / orig_fs
    raw = (np.sin(2.0 * np.pi * 8.0 * t) + 0.5 * np.sin(2.0 * np.pi * 0.1 * t)).astype(np.float32)
    raw[200] = -10.6

    processed = preprocess_signal(raw, orig_fs=orig_fs, target_fs=300.0, clip_value=10.0)

    assert processed.ndim == 1
    assert processed.dtype == np.float32
    assert abs(len(processed) - 3000) <= 1
    assert np.all(np.isfinite(processed))
    assert float(processed.min()) >= -10.0
    assert float(processed.max()) <= 10.0


def test_ecg_augmenter_deterministic_and_non_mutating() -> None:
    """Az EcgAugmenter determinisztikus fix seeddel és nem módosítja az eredeti tömböt."""
    signal = np.sin(np.linspace(0.0, 20.0, 2700)).astype(np.float32)
    original_copy = signal.copy()

    aug_a = EcgAugmenter(
        invert_prob=0.5,
        noise_std=0.03,
        scale_range=(0.85, 1.15),
        rng=np.random.default_rng(42),
    )
    aug_b = EcgAugmenter(
        invert_prob=0.5,
        noise_std=0.03,
        scale_range=(0.85, 1.15),
        rng=np.random.default_rng(42),
    )

    out_a = aug_a(signal)
    out_b = aug_b(signal)

    np.testing.assert_array_equal(signal, original_copy)
    assert out_a.shape == signal.shape
    assert out_a.dtype == np.float32
    np.testing.assert_array_equal(out_a, out_b)
    assert not np.allclose(out_a, signal)


def test_ecg_augmenter_pure_polarity_inversion() -> None:
    """`invert_prob=1.0`, `noise_std=0.0`, `scale_range=(1.0, 1.0)` pontosan negálja a jelet."""
    signal = np.linspace(-2.0, 3.0, 500, dtype=np.float32)
    inverter = EcgAugmenter(
        invert_prob=1.0,
        noise_std=0.0,
        scale_range=(1.0, 1.0),
        rng=np.random.default_rng(0),
    )
    out = inverter(signal)
    np.testing.assert_allclose(out, -signal, atol=1e-6)
