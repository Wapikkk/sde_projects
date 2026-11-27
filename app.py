import pandas as pd
import streamlit as st

from testbed.data import DataError, prepare_dataset
from testbed.ui import explore, modeling, results, sidebar


def main() -> None:
    st.set_page_config(page_title="Placement ML Testbed", page_icon="🎓", layout="wide")
    st.title("🎓 Placement ML Testbed")
    st.caption("Testbed eksperimen prediksi penempatan kerja mahasiswa")

    selection = sidebar.data_section()
    config = sidebar.protocol_section()

    try:
        dataset = prepare_dataset(
            selection.frame, selection.target, selection.drop_columns, selection.deduplicate
        )
    except DataError as error:
        st.error(str(error))
        st.stop()

    signature = (
        selection.name, selection.target, tuple(selection.drop_columns), selection.deduplicate,
        int(pd.util.hash_pandas_object(selection.frame).sum()), config.protocol, config.scaler, config.test_size,
        config.cv_folds, config.cv_repeats, config.seed,
    )

    tabs = st.tabs([
        "📊 Data", "📈 EDA", "⚙️ Preprocessing", "🧪 Eksperimen",
        "🏆 Hasil", "🔮 Prediksi", "🗂️ Riwayat",
    ])
    with tabs[0]:
        explore.render_overview(selection)
    with tabs[1]:
        explore.render_eda(selection)
    with tabs[2]:
        explore.render_preprocessing(dataset, config.scaler)
    with tabs[3]:
        modeling.render_experiment(dataset, config, signature)
    with tabs[4]:
        results.render_results(signature)
    with tabs[5]:
        results.render_prediction(signature)
    with tabs[6]:
        results.render_history()


if __name__ == "__main__":
    main()
