import json
import re

import pandas as pd
import streamlit as st

from testbed import plots, statistics
from testbed.config import METRICS, PROTOCOL_GROUPED
from testbed.experiment import ExperimentResult, feature_importance

_NO_RESULT = "No result. Jalankan eksperimen di tab **Eksperimen**."


def _current_result(signature: tuple) -> ExperimentResult | None:
    result = st.session_state.get("result")
    if result is None:
        st.info(_NO_RESULT)
    elif st.session_state.result_signature != signature:
        st.warning("Konfigurasi data atau protokol sudah berubah. Jalankan ulang eksperimen.")
        return None
    return result


def render_results(signature: tuple) -> None:
    st.header("Hasil evaluasi")
    result = _current_result(signature)
    if result is None:
        return

    best = result.models[0]
    st.success(
        f"Model terbaik menurut CV F1: **{best.name}** "
        f"(CV F1 {best.cv_scores['f1'].mean():.4f} ± {best.cv_scores['f1'].std():.4f}, "
        f"Test F1 {best.test_scores['f1']:.4f})"
    )
    dataset_name, target, dropped, deduplicated = signature[:4]
    st.caption(
        f"Target: **{target}** · {result.config.protocol} · "
        f"duplikat {'dibuang' if deduplicated else 'dipertahankan'} · "
        f"{result.n_train} data latih, {len(result.y_test)} data uji · "
        f"{result.config.cv_folds}-fold x {result.config.cv_repeats}"
    )

    leaderboard = result.leaderboard()
    compact = leaderboard[[c for c in leaderboard.columns if not c.endswith(" std")]]
    st.dataframe(
        compact.style.format(precision=4).highlight_max(
            subset=[c for c in compact.columns if c.startswith(("CV ", "Test "))], color="#2e7d3255"
        ),
        width="stretch", hide_index=True,
    )

    st.plotly_chart(plots.metric_comparison(result, "cv"), width="stretch")
    st.plotly_chart(plots.metric_comparison(result, "test"), width="stretch")

    metric = st.selectbox("Metrik untuk analisis per fold", list(METRICS), index=4,
                          format_func=METRICS.get)
    st.plotly_chart(plots.fold_boxplot(result, metric), width="stretch")
    _render_statistics(result, metric)

    st.subheader("Analisis per model")
    name = st.selectbox("Model", [m.name for m in result.models])
    model = result.get(name)
    left, right = st.columns(2)
    left.plotly_chart(
        plots.confusion_heatmap(model.confusion, result.classes, f"Confusion matrix: {name}"),
        width="stretch",
    )
    cache = st.session_state.setdefault("importance", {})
    if name not in cache:
        cache[name] = feature_importance(result, name)
    right.plotly_chart(plots.importance_bar(cache[name], name), width="stretch")
    with right.expander(f"Tabel permutation importance: {name}"):
        st.dataframe(
            cache[name].style.format({"Penurunan F1": "{:.4f}", "Std": "{:.4f}"}),
            width="stretch", hide_index=True,
        )
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        st.download_button(
            "Unduh permutation importance (CSV)", cache[name].to_csv(index=False),
            f"permutation_importance_{slug}.csv", "text/csv", key=f"importance_{slug}",
        )
    if model.params:
        st.write("Hyperparameter yang dipakai:", model.params)

    if len(result.classes) == 2:
        st.plotly_chart(plots.roc_curves(result), width="stretch")

    st.subheader("Unduh untuk artikel")
    run_config = {
        "dataset": dataset_name,
        "target": target,
        "drop_columns": list(dropped),
        "deduplicate": deduplicated,
        **result.config.to_dict(),
    }
    protocol = "grouped" if result.config.protocol == PROTOCOL_GROUPED else "acak"
    suffix = f"{target}_{protocol}{'_dedup' if deduplicated else ''}"

    buttons = st.columns(3)
    buttons[0].download_button(
        "Leaderboard (CSV)", leaderboard.to_csv(index=False),
        f"leaderboard_{suffix}.csv", "text/csv",
    )
    buttons[1].download_button(
        "Skor per fold (CSV)", result.fold_scores().to_csv(index=False),
        f"fold_scores_{suffix}.csv", "text/csv",
    )
    buttons[2].download_button(
        "Konfigurasi (JSON)", json.dumps(run_config, indent=2),
        f"config_{suffix}.json", "application/json",
    )


def _render_statistics(result: ExperimentResult, metric: str) -> None:
    st.subheader("Uji signifikansi")
    p_value = statistics.friedman_test(result, metric)
    if p_value is not None:
        st.write(f"Uji Friedman antar semua model: p-value = **{p_value:.4g}**")
    table = statistics.compare_with_best(result, metric)
    if table.empty:
        st.info("Butuh minimal dua model untuk perbandingan.")
        return
    st.dataframe(table.style.format(precision=4), width="stretch", hide_index=True)
    st.caption(
        "Wilcoxon signed-rank dengan koreksi Holm. Fold cross-validation saling bergantung, "
        "jadi p-value ini bersifat indikatif."
    )


def render_prediction(signature: tuple) -> None:
    st.header("Coba prediksi")
    result = _current_result(signature)
    if result is None:
        return

    name = st.selectbox("Model untuk prediksi", [m.name for m in result.models])
    reference = result.X_test
    values = {}
    with st.form("prediction"):
        columns = st.columns(3)
        for i, feature in enumerate(reference.columns):
            series = reference[feature].dropna()
            slot = columns[i % 3]
            if pd.api.types.is_integer_dtype(series):
                values[feature] = slot.number_input(feature, value=int(series.median()), step=1)
            elif pd.api.types.is_numeric_dtype(series):
                values[feature] = slot.number_input(feature, value=float(series.median()))
            else:
                values[feature] = slot.selectbox(feature, sorted(series.astype(str).unique()))
        submitted = st.form_submit_button("Prediksi", type="primary")

    if submitted:
        pipeline = result.get(name).pipeline
        probabilities = pipeline.predict_proba(pd.DataFrame([values]))[0]
        label = result.classes[probabilities.argmax()]
        st.metric(f"Prediksi {signature[1]}", label, f"probabilitas {probabilities.max():.1%}",
                  delta_color="off")
        st.dataframe(
            pd.DataFrame({"Kelas": result.classes, "Probabilitas": probabilities}), hide_index=True
        )


def render_history() -> None:
    st.header("Riwayat eksperimen")
    history = st.session_state.get("history")
    if not history:
        st.info(_NO_RESULT)
        return
    table = pd.DataFrame(history)
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("Unduh riwayat (CSV)", table.to_csv(index=False), "riwayat.csv", "text/csv")
    st.caption("Riwayat tersimpan selama sesi browser. Unduh sebelum menutup halaman.")
