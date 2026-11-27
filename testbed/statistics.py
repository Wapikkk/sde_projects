import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, friedmanchisquare, wilcoxon

from testbed.experiment import ExperimentResult


def chi_square_table(df: pd.DataFrame, target: str, max_levels: int = 20) -> pd.DataFrame:
    rows = []
    for feature in df.columns.drop(target):
        values = df[feature]
        binned = pd.api.types.is_numeric_dtype(values) and values.nunique() > max_levels
        if binned:
            values = pd.qcut(values, 5, duplicates="drop")

        table = pd.crosstab(values, df[target])
        if min(table.shape) < 2:
            continue

        chi2, p_value, dof, _ = chi2_contingency(table)
        n = table.to_numpy().sum()
        rows.append({
            "Fitur": feature,
            "Chi-square": chi2,
            "df": dof,
            "p-value": p_value,
            "Cramer's V": np.sqrt(chi2 / n / (min(table.shape) - 1)),
            "Signifikan (0.05)": "Ya" if p_value < 0.05 else "Tidak",
            "Dikelompokkan": "Ya (kuantil)" if binned else "Tidak",
        })

    columns = [
        "Fitur", "Chi-square", "df", "p-value", "Cramer's V", "Signifikan (0.05)", "Dikelompokkan",
    ]
    result = pd.DataFrame(rows, columns=columns)
    return result.sort_values("Cramer's V", ascending=False, ignore_index=True)


def friedman_test(result: ExperimentResult, metric: str = "f1") -> float | None:
    if len(result.models) < 3:
        return None
    scores = [m.cv_scores[metric] for m in result.models]
    if all(np.allclose(s, scores[0]) for s in scores[1:]):
        return None
    return float(friedmanchisquare(*scores).pvalue)


def compare_with_best(result: ExperimentResult, metric: str = "f1") -> pd.DataFrame:
    best, *others = result.models
    rows = []
    for model in others:
        difference = best.cv_scores[metric] - model.cv_scores[metric]
        p_value = 1.0 if np.allclose(difference, 0) else float(wilcoxon(difference).pvalue)
        rows.append({
            "Pembanding": f"{best.name} vs {model.name}",
            "Selisih rata-rata": difference.mean(),
            "p-value": p_value,
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table

    order = np.argsort(table["p-value"].to_numpy())
    scaled = table["p-value"].to_numpy()[order] * (len(table) - np.arange(len(table)))
    adjusted = np.empty(len(table))
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    table["p-value (Holm)"] = adjusted
    table["Signifikan (0.05)"] = np.where(adjusted < 0.05, "Ya", "Tidak")
    return table
