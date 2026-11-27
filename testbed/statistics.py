import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from testbed.experiment import ExperimentResult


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
