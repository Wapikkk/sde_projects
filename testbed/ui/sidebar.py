from dataclasses import dataclass

import pandas as pd
import streamlit as st

from testbed.config import DEFAULT_DATA_PATH, DEFAULT_SEED, DEFAULT_TARGET, PROTOCOLS, SCALERS
from testbed.data import load_csv
from testbed.experiment import ExperimentConfig


@dataclass
class DataSelection:
    name: str
    frame: pd.DataFrame
    target: str
    drop_columns: list[str]
    deduplicate: bool


@st.cache_data(show_spinner=False)
def _cached_load(source) -> pd.DataFrame:
    return load_csv(source)


def data_section() -> DataSelection:
    st.sidebar.header("1. Data")
    uploaded = st.sidebar.file_uploader(
        "Unggah CSV (opsional)", type=["csv"], help="Kosongkan untuk memakai collegePlace.csv."
    )
    try:
        frame = _cached_load(uploaded or DEFAULT_DATA_PATH)
    except Exception as error:
        st.error(f"Gagal membaca CSV: {error}")
        st.stop()

    columns = frame.columns.tolist()
    default = columns.index(DEFAULT_TARGET) if DEFAULT_TARGET in columns else len(columns) - 1
    target = st.sidebar.selectbox("Kolom target", columns, index=default)
    drop_columns = st.sidebar.multiselect("Fitur yang diabaikan", [c for c in columns if c != target])
    deduplicate = st.sidebar.checkbox("Buang baris duplikat", value=False)
    name = uploaded.name if uploaded else DEFAULT_DATA_PATH.name
    return DataSelection(name, frame, target, drop_columns, deduplicate)


def protocol_section() -> ExperimentConfig:
    st.sidebar.header("2. Protokol evaluasi")
    protocol = st.sidebar.radio(
        "Cara membagi data", PROTOCOLS,
        help="Grouped: baris dengan nilai fitur identik tidak tersebar ke data latih dan uji sekaligus.",
    )
    scaler = st.sidebar.selectbox("Scaler numerik", SCALERS)
    test_size = st.sidebar.slider("Proporsi data uji", 0.1, 0.4, 0.2, 0.05)
    cv_folds = st.sidebar.slider("Jumlah fold CV", 3, 10, 5)
    cv_repeats = st.sidebar.slider("Ulangan CV", 1, 5, 3)
    seed = st.sidebar.number_input("Random seed", 0, 99999, DEFAULT_SEED)
    return ExperimentConfig(
        model_names=[], protocol=protocol, scaler=scaler, test_size=test_size,
        cv_folds=cv_folds, cv_repeats=cv_repeats, seed=int(seed),
    )
