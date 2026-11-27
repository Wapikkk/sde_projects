from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from testbed.config import MAX_CLASSES


class DataError(ValueError):
    """Data tidak dapat dipakai untuk klasifikasi."""

@dataclass
class Dataset:
    X: pd.DataFrame
    y: np.ndarray
    classes: list[str]
    groups: np.ndarray


def load_csv(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    if df.empty or df.shape[1] < 2:
        raise DataError("CSV harus memiliki minimal satu baris dan dua kolom.")
    return df


def profile(df: pd.DataFrame, target: str) -> dict[str, int]:
    features = [c for c in df.columns if c != target]
    labels_per_profile = df.groupby(features, dropna=False)[target].nunique()
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "unique_profiles": len(labels_per_profile),
        "conflicting_profiles": int((labels_per_profile > 1).sum()),
    }


def prepare_dataset(
    df: pd.DataFrame,
    target: str,
    drop_columns: list[str] | None = None,
    deduplicate: bool = False,
) -> Dataset:
    if target not in df.columns:
        raise DataError(f"Kolom target '{target}' tidak ditemukan.")

    data = df.drop(columns=drop_columns or []).dropna(subset=[target])
    if deduplicate:
        data = data.drop_duplicates()
    data = data.reset_index(drop=True)

    X = data.drop(columns=[target]).dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise DataError("Tidak ada fitur tersisa. Kurangi kolom yang diabaikan.")

    bool_columns = X.select_dtypes(include="bool").columns
    X = X.astype({c: str for c in bool_columns})

    encoder = LabelEncoder()
    y = encoder.fit_transform(data[target].astype(str))
    n_classes = len(encoder.classes_)
    if not 2 <= n_classes <= MAX_CLASSES:
        raise DataError(
            f"Target '{target}' memiliki {n_classes} nilai unik. "
            f"Klasifikasi membutuhkan 2 sampai {MAX_CLASSES} kelas."
        )

    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    return Dataset(X=X, y=y, classes=[str(c) for c in encoder.classes_], groups=groups)
