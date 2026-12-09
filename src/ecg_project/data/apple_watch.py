"""Apple Watch egyvezetékes EKG CSV-export betöltő (HU/EN, adatvédelmi szűréssel)."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MIN_SIGNAL_SAMPLES = 100
_NUMERIC_ROW_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?$")
_SAMPLE_RATE_RE = re.compile(r"(\d+(?:[.,]\d+)?)")

_CLASSIFICATION_KEYS = {"osztályozás", "classification"}
_SAMPLE_RATE_KEYS = {"mintavételezés", "sample rate"}
_UNIT_KEYS = {"egység", "unit"}


@dataclass(frozen=True)
class AppleWatchRecord:
    """Anonymizált Apple Watch EKG felvétel kizárólag technikai metaadatokkal."""

    filename: str
    signal: np.ndarray
    fs: float
    unit: str
    apple_classification: str | None
    mapped_label: str | None


def map_apple_classification(raw_label: str | None) -> str | None:
    """Leképezi az Apple Watch (HU/EN) osztályozását a 4 PhysioNet címkére (`N`, `O`, `A`, `~`).

    Args:
        raw_label: Az Apple Watch CSV `Osztályozás` / `Classification` mezőjének értéke.

    Returns:
        `"N"`, `"A"`, `"~"`, `"O"`, vagy `None`, ha nem ismert / üres.
    """
    if raw_label is None:
        return None
    normalized = raw_label.strip().lower()
    if not normalized:
        return None

    if "szinuszritmus" in normalized or "sinus rhythm" in normalized:
        return "N"
    if "pitvarfibrilláció" in normalized or "atrial fibrillation" in normalized:
        return "A"
    if "gyenge felvétel" in normalized or "poor recording" in normalized:
        return "~"
    other_tokens = (
        "nem meghatározható",
        "inconclusive",
        "alacsony",
        "magas",
        "low heart rate",
        "high heart rate",
    )
    if any(token in normalized for token in other_tokens):
        return "O"
    return None


def _strip_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1].strip()
    return text


def parse_apple_watch_csv_text(text: str, filename: str = "uploaded.csv") -> AppleWatchRecord:
    """Beolvas egy Apple Watch EKG CSV szöveget személyes adatok (PII) tárolása nélkül.

    Támogatja a magyar (tizedesvesszős) és az angol (tizedespontos) Apple Health
    formátumot. Kizárólag a technikai fejléckulcsokat (`osztályozás`/`classification`,
    `mintavételezés`/`sample rate`, `egység`/`unit`) és az egyoszlopos numerikus
    jelsorokat olvassa ki.

    Args:
        text: A CSV fájl teljes UTF-8 szöveges tartalma.
        filename: A felvétel fájlneve (csak azonosításhoz).

    Returns:
        `AppleWatchRecord` 1D `np.float32` jeltömbbel.

    Raises:
        ValueError: Ha a mintavételezési frekvencia hiányzik / nem pozitív,
            vagy kevesebb mint 100 numerikus minta található.
    """
    cleaned = text.lstrip("\ufeff")
    apple_classification: str | None = None
    fs = 0.0
    unit = "µV"
    samples: list[float] = []

    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        candidate = _strip_quotes(stripped)
        if _NUMERIC_ROW_RE.fullmatch(candidate):
            samples.append(float(candidate.replace(",", ".")))
            continue

        if "," not in stripped:
            continue

        raw_key, raw_value = stripped.split(",", 1)
        key = _strip_quotes(raw_key).lower()
        value = _strip_quotes(raw_value)

        if key in _CLASSIFICATION_KEYS:
            apple_classification = value or None
        elif key in _SAMPLE_RATE_KEYS:
            match = _SAMPLE_RATE_RE.search(value)
            if match is not None:
                fs = float(match.group(1).replace(",", "."))
        elif key in _UNIT_KEYS and value:
            unit = value

    if fs <= 0.0:
        raise ValueError(
            f"Érvénytelen vagy hiányzó mintavételezési frekvencia a CSV-ben ({filename})."
        )
    if len(samples) < MIN_SIGNAL_SAMPLES:
        raise ValueError(
            f"Túl kevés numerikus EKG minta ({len(samples)} < {MIN_SIGNAL_SAMPLES}) a CSV-ben."
        )

    return AppleWatchRecord(
        filename=filename,
        signal=np.asarray(samples, dtype=np.float32),
        fs=fs,
        unit=unit,
        apple_classification=apple_classification,
        mapped_label=map_apple_classification(apple_classification),
    )


def load_apple_watch_csv(csv_path: Path) -> AppleWatchRecord:
    """Betölt egy Apple Watch EKG CSV fájlt lemezről UTF-8-SIG kódolással.

    Args:
        csv_path: A CSV fájl útvonala.

    Returns:
        Anonymizált `AppleWatchRecord`.

    Raises:
        FileNotFoundError: Ha a megadott fájl nem létezik.
        ValueError: Ha a CSV tartalma érvénytelen.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Nem található az Apple Watch CSV fájl: {path}")
    text = path.read_text(encoding="utf-8-sig")
    return parse_apple_watch_csv_text(text, filename=path.name)
