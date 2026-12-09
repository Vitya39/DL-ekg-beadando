"""Kizárólag tanításhoz használható EKG adat-augmentáció."""

import numpy as np


class EcgAugmenter:
    """Stochasztikus EKG-augmentáció tanító mintákhoz.

    Alkalmazott transzformációk:
        1. Véletlen polaritás-fordítás (`-signal`, `invert_prob` valószínűséggel).
        2. Enyhe véletlen amplitúdó-skálázás (`scale_range` intervallumból).
        3. Enyhe additív Gauss-zaj (`N(0, noise_std^2)`).

    Fontos: nem módosíthatja helyben (in-place) a bemeneti tömböt!
    """

    def __init__(
        self,
        invert_prob: float = 0.5,
        noise_std: float = 0.03,
        scale_range: tuple[float, float] = (0.85, 1.15),
        rng: np.random.Generator | None = None,
    ) -> None:
        """Inicializálja az augmentert és validálja a paramétereket.

        Args:
            invert_prob: Polaritás-fordítás valószínűsége (`0.0 <= invert_prob <= 1.0`).
            noise_std: Additív Gauss-zaj szórása (`>= 0.0`).
            scale_range: `(min_scale, max_scale)` amplitúdó-skálázási tartomány
                (`0 < min_scale <= max_scale`).
            rng: Opcionális `np.random.Generator` a reprodukálhatósághoz.

        Raises:
            ValueError: Ha bármelyik paraméter tartományon kívül esik.
        """
        if not (0.0 <= invert_prob <= 1.0):
            raise ValueError("Az invert_prob értékének 0.0 és 1.0 között kell lennie.")
        if noise_std < 0.0:
            raise ValueError("A noise_std értékének nemnegatívnak kell lennie.")
        if len(scale_range) != 2:
            raise ValueError("A scale_range pontosan két értékből álljon: (min_scale, max_scale).")

        min_scale, max_scale = scale_range
        if not (0.0 < min_scale <= max_scale):
            raise ValueError("A scale_range-re teljesülnie kell: 0 < min_scale <= max_scale.")

        self.invert_prob = invert_prob
        self.noise_std = noise_std
        self.scale_range = (min_scale, max_scale)
        self.rng = rng if rng is not None else np.random.default_rng()

    def __call__(
        self,
        signal: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Augmentál egy 1D EKG-jelet anélkül, hogy az eredeti tömböt módosítaná.

        Args:
            signal: 1D EKG-jel.
            rng: Opcionális `np.random.Generator`, amely felülírja a `self.rng`-t erre a hívásra.

        Returns:
            Augmentált 1D `np.float32` jel az eredetivel azonos alakban.

        Raises:
            ValueError: Ha a bemeneti jel nem 1D vagy üres.
        """
        arr = np.asarray(signal)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(
                f"A bemeneti jelnek nem üres 1D tömbnek kell lennie (kapott alak: {arr.shape})."
            )

        generator = rng if rng is not None else self.rng
        out = arr.astype(np.float32, copy=True)

        if self.invert_prob > 0.0 and generator.random() < self.invert_prob:
            out = -out

        min_scale, max_scale = self.scale_range
        scale = (
            min_scale
            if min_scale == max_scale
            else float(generator.uniform(min_scale, max_scale))
        )
        out = out * np.float32(scale)

        if self.noise_std > 0.0:
            noise = generator.normal(0.0, self.noise_std, size=out.shape).astype(np.float32)
            out = out + noise

        return out.astype(np.float32, copy=False)
