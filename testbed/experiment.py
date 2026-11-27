import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from testbed.config import DEFAULT_SEED, METRICS, PROTOCOL_GROUPED
from testbed.data import DataError, Dataset
from testbed.models import REGISTRY
from testbed.preprocessing import build_preprocessor


@dataclass
class ExperimentConfig:
    model_names: list[str]
    protocol: str = PROTOCOL_GROUPED
    scaler: str = "StandardScaler"
    test_size: float = 0.2
    cv_folds: int = 5
    cv_repeats: int = 3
    tune: bool = False
    seed: int = DEFAULT_SEED
    params: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    params: dict
    cv_scores: dict[str, np.ndarray]
    test_scores: dict[str, float]
    train_accuracy: float
    fit_seconds: float
    confusion: np.ndarray
    probabilities: np.ndarray


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    models: list[ModelResult]
    X_test: pd.DataFrame
    y_test: np.ndarray
    classes: list[str]
    n_train: int

    def get(self, name: str) -> ModelResult:
        return next(m for m in self.models if m.name == name)

    def leaderboard(self) -> pd.DataFrame:
        rows = []
        for m in self.models:
            row = {"Model": m.name}
            for key, label in METRICS.items():
                row[f"CV {label}"] = m.cv_scores[key].mean()
                row[f"CV {label} std"] = m.cv_scores[key].std()
                row[f"Test {label}"] = m.test_scores[key]
            row["Train Accuracy"] = m.train_accuracy
            row["Waktu latih (detik)"] = m.fit_seconds
            rows.append(row)
        return pd.DataFrame(rows)

    def fold_scores(self) -> pd.DataFrame:
        frames = []
        for m in self.models:
            frame = pd.DataFrame(m.cv_scores).rename(columns=METRICS)
            frame.insert(0, "Fold", np.arange(1, len(frame) + 1))
            frame.insert(0, "Model", m.name)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)


def make_splits(y, groups, n_splits: int, seed: int, protocol: str) -> list:
    if protocol == PROTOCOL_GROUPED:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        groups = None
    return list(splitter.split(np.zeros(len(y)), y, groups))


def holdout_split(dataset: Dataset, config: ExperimentConfig) -> tuple[np.ndarray, np.ndarray]:
    if config.protocol == PROTOCOL_GROUPED:
        n_splits = max(2, round(1 / config.test_size))
        return make_splits(dataset.y, dataset.groups, n_splits, config.seed, config.protocol)[0]
    indices = np.arange(len(dataset.y))
    train, test = train_test_split(
        indices, test_size=config.test_size, stratify=dataset.y, random_state=config.seed
    )
    return train, test


def compute_metrics(y_true, y_pred, probabilities) -> dict[str, float]:
    n_classes = probabilities.shape[1]
    try:
        if n_classes == 2:
            auc = roc_auc_score(y_true, probabilities[:, 1])
        else:
            auc = roc_auc_score(
                y_true, probabilities, multi_class="ovr", average="macro", labels=np.arange(n_classes)
            )
    except ValueError:
        auc = np.nan
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": auc,
    }


def _build_pipeline(name: str, X: pd.DataFrame, config: ExperimentConfig, params: dict) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor(X, config.scaler)),
        ("model", REGISTRY[name].build(config.seed, **params)),
    ])


def _evaluate_model(
    name: str,
    config: ExperimentConfig,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    g_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> ModelResult:
    spec = REGISTRY[name]
    params = {**spec.defaults(), **config.params.get(name, {})}

    if config.tune and spec.grid:
        search = GridSearchCV(
            _build_pipeline(name, X_train, config, params),
            {f"model__{k}": v for k, v in spec.grid.items()},
            cv=make_splits(y_train, g_train, config.cv_folds, config.seed, config.protocol),
            scoring="f1_macro",
            n_jobs=-1,
            refit=False,
        )
        search.fit(X_train, y_train)
        params.update({k.removeprefix("model__"): v for k, v in search.best_params_.items()})

    fold_metrics = []
    for repeat in range(config.cv_repeats):
        splits = make_splits(y_train, g_train, config.cv_folds, config.seed + repeat, config.protocol)
        for fit_idx, val_idx in splits:
            pipeline = _build_pipeline(name, X_train, config, params)
            pipeline.fit(X_train.iloc[fit_idx], y_train[fit_idx])
            X_val = X_train.iloc[val_idx]
            fold_metrics.append(
                compute_metrics(y_train[val_idx], pipeline.predict(X_val), pipeline.predict_proba(X_val))
            )

    pipeline = _build_pipeline(name, X_train, config, params)
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    y_pred = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)

    return ModelResult(
        name=name,
        pipeline=pipeline,
        params=params if spec.params else {},
        cv_scores={key: np.array([f[key] for f in fold_metrics]) for key in METRICS},
        test_scores=compute_metrics(y_test, y_pred, probabilities),
        train_accuracy=accuracy_score(y_train, pipeline.predict(X_train)),
        fit_seconds=fit_seconds,
        confusion=confusion_matrix(y_test, y_pred, labels=np.arange(probabilities.shape[1])),
        probabilities=probabilities,
    )


def run_experiment(
    dataset: Dataset,
    config: ExperimentConfig,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> ExperimentResult:
    if not config.model_names:
        raise DataError("Pilih minimal satu model.")

    min_class = np.bincount(dataset.y).min()
    if min_class < config.cv_folds * 2:
        raise DataError(
            f"Kelas terkecil hanya {min_class} baris. Butuh minimal {config.cv_folds * 2} "
            f"untuk {config.cv_folds}-fold cross-validation."
        )

    train_idx, test_idx = holdout_split(dataset, config)
    if len(test_idx) < 0.5 * config.test_size * len(dataset.y):
        raise DataError(
            f"Data uji hanya {len(test_idx)} baris karena variasi profil fitur terlalu sedikit "
            "untuk protokol grouped. Tambah fitur atau pakai protokol Stratified acak."
        )
    X_train, X_test = dataset.X.iloc[train_idx], dataset.X.iloc[test_idx]
    y_train, y_test = dataset.y[train_idx], dataset.y[test_idx]
    if len(np.unique(y_train)) != len(dataset.classes):
        raise DataError("Data latih tidak memuat semua kelas. Ubah seed atau test size.")

    results = []
    for i, name in enumerate(config.model_names):
        if on_progress:
            on_progress(i, len(config.model_names), name)
        results.append(
            _evaluate_model(
                name, config, X_train, y_train, dataset.groups[train_idx], X_test, y_test
            )
        )

    results.sort(key=lambda m: m.cv_scores["f1"].mean(), reverse=True)
    return ExperimentResult(
        config=config,
        models=results,
        X_test=X_test,
        y_test=y_test,
        classes=dataset.classes,
        n_train=len(train_idx),
    )


def feature_importance(result: ExperimentResult, model_name: str, repeats: int = 10) -> pd.DataFrame:
    importance = permutation_importance(
        result.get(model_name).pipeline,
        result.X_test,
        result.y_test,
        scoring="f1_macro",
        n_repeats=repeats,
        random_state=result.config.seed,
    )
    return pd.DataFrame({
        "Fitur": result.X_test.columns,
        "Penurunan F1": importance.importances_mean,
        "Std": importance.importances_std,
    }).sort_values("Penurunan F1", ascending=False)
