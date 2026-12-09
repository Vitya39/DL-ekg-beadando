"""Klasszikus gépi tanulási baseline modell (StandardScaler + RandomForest)."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_baseline_pipeline(seed: int = 42) -> Pipeline:
    """Felépíti a scikit-learn baseline osztályozó pipeline-t.

    Args:
        seed: Véletlenszám-mag a reprodukálható tanításhoz.

    Returns:
        `StandardScaler` + `RandomForestClassifier` lépésekből álló `Pipeline`.
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
