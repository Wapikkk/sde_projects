from collections.abc import Callable
from dataclasses import dataclass

from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: int | float
    minimum: int | float
    maximum: int | float
    step: int | float


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    build: Callable  # (seed, **params) -> estimator
    params: tuple[Param, ...] = ()
    grid: dict | None = None  # ruang pencarian untuk tuning otomatis

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}


def _n_estimators(default: int) -> Param:
    return Param("n_estimators", "Jumlah pohon", default, 50, 500, 50)


def _max_depth(default: int) -> Param:
    return Param("max_depth", "Kedalaman maksimum", default, 2, 20, 1)


def _learning_rate(default: float) -> Param:
    return Param("learning_rate", "Learning rate", default, 0.01, 0.5, 0.01)


def _min_leaf(default: int) -> Param:
    return Param("min_samples_leaf", "Minimum sampel per daun", default, 1, 50, 1)


MAIN_MODELS = (
    ModelSpec(
        name="XGBoost",
        description="Gradient boosting dengan regularisasi.",
        build=lambda seed, **p: XGBClassifier(random_state=seed, n_jobs=1, **p),
        params=(_n_estimators(200), _max_depth(4), _learning_rate(0.05)),
        grid={"n_estimators": [100, 200], "max_depth": [3, 4, 6], "learning_rate": [0.03, 0.1]},
    ),
    ModelSpec(
        name="HistGradient Boosting",
        description="Gradient boosting berbasis histogram dari scikit-learn.",
        build=lambda seed, **p: HistGradientBoostingClassifier(random_state=seed, **p),
        params=(Param("max_iter", "Jumlah iterasi", 100, 50, 500, 50), _max_depth(4), _learning_rate(0.05)),
        grid={"max_iter": [100, 200], "max_depth": [3, 4, 6], "learning_rate": [0.03, 0.1]},
    ),
    ModelSpec(
        name="Decision Tree",
        description="Satu pohon keputusan; paling mudah diinterpretasi.",
        build=lambda seed, **p: DecisionTreeClassifier(random_state=seed, **p),
        params=(_max_depth(6), _min_leaf(5)),
        grid={"max_depth": [4, 6, 8, 10], "min_samples_leaf": [1, 5, 10]},
    ),
    ModelSpec(
        name="Random Forest",
        description="Bagging banyak pohon acak.",
        build=lambda seed, **p: RandomForestClassifier(random_state=seed, n_jobs=1, **p),
        params=(_n_estimators(300), _max_depth(8), _min_leaf(3)),
        grid={"n_estimators": [200], "max_depth": [6, 8, 12], "min_samples_leaf": [1, 3, 5]},
    ),
    ModelSpec(
        name="Gradient Boosting",
        description="Boosting pohon bertahap.",
        build=lambda seed, **p: GradientBoostingClassifier(random_state=seed, **p),
        params=(_n_estimators(100), _max_depth(3), _learning_rate(0.05)),
        grid={"n_estimators": [100, 200], "max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1]},
    ),
)

BASELINE = ModelSpec(
    name="Naive Bayes (baseline)",
    description="Pembanding dasar sederhana.",
    build=lambda seed, **p: GaussianNB(),
)

REGISTRY = {spec.name: spec for spec in (*MAIN_MODELS, BASELINE)}
