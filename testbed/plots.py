import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve

from testbed.config import METRICS
from testbed.experiment import ExperimentResult


def target_distribution(df: pd.DataFrame, target: str) -> go.Figure:
    counts = df[target].astype(str).value_counts().rename_axis(target).reset_index(name="Jumlah")
    return px.bar(counts, x=target, y="Jumlah", color=target, text="Jumlah",
                  title=f"Distribusi kelas: {target}")


def numeric_by_target(df: pd.DataFrame, feature: str, target: str) -> go.Figure:
    data = df.assign(**{target: df[target].astype(str)})
    return px.box(data, x=target, y=feature, color=target, title=f"{feature} berdasarkan {target}")


def category_by_target(df: pd.DataFrame, feature: str, target: str) -> go.Figure:
    share = pd.crosstab(df[feature].astype(str), df[target].astype(str), normalize="index")
    data = share.reset_index().melt(id_vars=feature, var_name=target, value_name="Proporsi")
    return px.bar(data, x=feature, y="Proporsi", color=target, text_auto=".0%",
                  title=f"Proporsi {target} per {feature}")


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    corr = df.corr(numeric_only=True)
    return px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                     title="Korelasi antar kolom numerik")


def metric_comparison(result: ExperimentResult, source: str) -> go.Figure:
    """source: 'cv' (dengan error bar standar deviasi) atau 'test'."""
    names = [m.name for m in result.models]
    figure = go.Figure()
    for key, label in METRICS.items():
        if source == "cv":
            values = [m.cv_scores[key].mean() for m in result.models]
            error = {"type": "data", "array": [m.cv_scores[key].std() for m in result.models]}
        else:
            values = [m.test_scores[key] for m in result.models]
            error = None
        figure.add_bar(name=label, x=names, y=values, error_y=error)
    title = "Rata-rata cross-validation (± std)" if source == "cv" else "Data uji (holdout)"
    figure.update_layout(barmode="group", title=title, yaxis_range=[0, 1.05])
    return figure


def fold_boxplot(result: ExperimentResult, metric: str) -> go.Figure:
    figure = go.Figure()
    for model in result.models:
        figure.add_box(y=model.cv_scores[metric], name=model.name, boxpoints="all")
    figure.update_layout(title=f"Sebaran {METRICS[metric]} per fold", showlegend=False)
    return figure


def confusion_heatmap(matrix: np.ndarray, classes: list[str], title: str) -> go.Figure:
    labels = [f"Kelas {c}" for c in classes]
    figure = px.imshow(matrix, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                       labels={"x": "Prediksi", "y": "Aktual"}, title=title)
    figure.update_coloraxes(showscale=False)
    return figure


def roc_curves(result: ExperimentResult) -> go.Figure:
    """Kurva ROC data uji; hanya untuk klasifikasi biner."""
    figure = go.Figure()
    for model in result.models:
        fpr, tpr, _ = roc_curve(result.y_test, model.probabilities[:, 1])
        figure.add_scatter(x=fpr, y=tpr, mode="lines",
                           name=f"{model.name} (AUC {model.test_scores['roc_auc']:.3f})")
    figure.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak",
                       line={"dash": "dash", "color": "gray"})
    figure.update_layout(title="Kurva ROC (data uji)", xaxis_title="False Positive Rate",
                         yaxis_title="True Positive Rate")
    return figure


def importance_bar(table: pd.DataFrame, model_name: str) -> go.Figure:
    figure = px.bar(table, x="Penurunan F1", y="Fitur", error_x="Std", orientation="h",
                    title=f"Permutation importance: {model_name}")
    figure.update_yaxes(autorange="reversed")
    return figure
