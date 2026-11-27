from dataclasses import replace
from datetime import datetime

import pandas as pd
import streamlit as st

from testbed.config import SCREENING_PATH
from testbed.data import DataError, Dataset
from testbed.experiment import ExperimentConfig, ExperimentResult, run_experiment
from testbed.models import BASELINE, MAIN_MODELS, REGISTRY


def render_experiment(dataset: Dataset, base_config: ExperimentConfig, signature: tuple) -> None:
    st.header("Konfigurasi eksperimen")

    names = st.multiselect(
        "Model", [spec.name for spec in MAIN_MODELS], default=[spec.name for spec in MAIN_MODELS]
    )
    if st.checkbox("Sertakan Naive Bayes sebagai baseline", value=True):
        names = [*names, BASELINE.name]
    tune = st.checkbox(
        "Tuning hyperparameter otomatis (Grid Search pada data latih, lebih lama)", value=False
    )

    params = {}
    with st.expander("Hyperparameter manual"):
        if tune:
            st.caption("Parameter yang ada di grid pencarian akan ditimpa hasil tuning.")
        for name in names:
            spec = REGISTRY[name]
            if not spec.params:
                continue
            st.markdown(f"**{name}** · {spec.description}")
            for column, p in zip(st.columns(len(spec.params)), spec.params):
                params.setdefault(name, {})[p.name] = column.slider(
                    p.label, p.minimum, p.maximum, p.default, p.step, key=f"{name}:{p.name}"
                )

    _show_screening()

    if st.button("Jalankan eksperimen", type="primary"):
        config = replace(base_config, model_names=names, tune=tune, params=params)
        bar = st.progress(0.0, text="Menyiapkan data...")
        try:
            result = run_experiment(
                dataset, config,
                on_progress=lambda i, n, name: bar.progress(i / n, text=f"Melatih {name}..."),
            )
        except DataError as error:
            bar.empty()
            st.error(str(error))
            return
        bar.progress(1.0, text="Selesai.")
        st.session_state.result = result
        st.session_state.result_signature = signature
        st.session_state.pop("importance", None)
        _log_run(result, signature)
        st.success("Eksperimen selesai. Buka tab **Hasil**.")


def _show_screening() -> None:
    if not SCREENING_PATH.exists():
        return
    with st.expander("Dasar pemilihan 5 model (penyaringan 12 kandidat pada collegePlace.csv)"):
        st.caption(
            "10-fold CV, 3 seed. Lima model dengan F1 tertinggi pada protokol grouped dipakai. "
            "Reproduksi: python scripts/screen_models.py"
        )
        st.dataframe(pd.read_csv(SCREENING_PATH), width="stretch", hide_index=True)


def _log_run(result: ExperimentResult, signature: tuple) -> None:
    """Catat ringkasan tiap run agar antar konfigurasi bisa dibandingkan."""
    history = st.session_state.setdefault("history", [])
    run_id = len({row["Run"] for row in history}) + 1
    config = result.config
    dataset_name, target, dropped, deduplicated = signature[:4]
    for model in result.models:
        history.append({
            "Run": run_id,
            "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Dataset": dataset_name,
            "Target": target,
            "Fitur diabaikan": ", ".join(dropped) or "-",
            "Dedup": deduplicated,
            "Protokol": config.protocol,
            "Scaler": config.scaler,
            "Test size": config.test_size,
            "Fold x ulangan": f"{config.cv_folds}x{config.cv_repeats}",
            "Seed": config.seed,
            "Tuning": config.tune,
            "Model": model.name,
            "Parameter": str(model.params),
            "CV F1": model.cv_scores["f1"].mean(),
            "CV Accuracy": model.cv_scores["accuracy"].mean(),
            "Test F1": model.test_scores["f1"],
            "Test Accuracy": model.test_scores["accuracy"],
        })
