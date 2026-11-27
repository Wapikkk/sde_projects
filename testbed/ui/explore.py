import pandas as pd
import streamlit as st

from testbed import plots
from testbed.data import Dataset, profile
from testbed.preprocessing import build_preprocessor, split_columns
from testbed.statistics import chi_square_table
from testbed.ui.sidebar import DataSelection


def render_overview(selection: DataSelection) -> None:
    st.header("Tinjauan dataset")
    summary = profile(selection.frame, selection.target)

    row1 = st.columns(3)
    row1[0].metric("Baris", summary["rows"])
    row1[1].metric("Kolom", summary["columns"])
    row1[2].metric("Missing values", summary["missing"])
    row2 = st.columns(3)
    row2[0].metric("Baris duplikat", summary["duplicates"])
    row2[1].metric("Profil fitur unik", summary["unique_profiles"])
    row2[2].metric("Profil dengan label berbeda", summary["conflicting_profiles"])

    if summary["duplicates"]:
        st.warning(
            f"{summary['duplicates']} dari {summary['rows']} baris adalah duplikat. Pada pembagian "
            "acak, baris identik bisa muncul di data latih dan data uji sehingga skor berisiko "
            "optimistis. Bandingkan protokol **Grouped (anti-leakage)**, pembagian acak, dan opsi "
            "**Buang baris duplikat**."
        )
    if summary["missing"]:
        st.info("Missing values diimputasi di dalam pipeline (median / modus dari data latih).")

    st.subheader("Sampel data")
    st.dataframe(selection.frame.head(20), width="stretch")
    st.subheader("Statistik deskriptif")
    st.dataframe(selection.frame.describe(include="all").T.astype(str), width="stretch")


def render_eda(selection: DataSelection) -> None:
    st.header("Exploratory Data Analysis")
    df = selection.frame.drop(columns=selection.drop_columns)
    target = selection.target
    numeric, categorical = split_columns(df.drop(columns=[target]))

    left, right = st.columns(2)
    left.plotly_chart(plots.target_distribution(df, target), width="stretch")
    with right:
        if numeric:
            feature = st.selectbox("Fitur numerik", numeric)
            st.plotly_chart(plots.numeric_by_target(df, feature, target), width="stretch")

    if categorical:
        feature = st.selectbox("Fitur kategorikal", categorical)
        st.plotly_chart(plots.category_by_target(df, feature, target), width="stretch")

    if len(df.select_dtypes(include="number").columns) > 1:
        st.plotly_chart(plots.correlation_heatmap(df), width="stretch")

    _render_chi_square(df.drop_duplicates() if selection.deduplicate else df, target)


def _render_chi_square(df: pd.DataFrame, target: str) -> None:
    st.subheader("Uji chi-square terhadap target")
    table = chi_square_table(df, target)
    if table.empty:
        st.info("Tidak ada fitur yang bisa diuji (tabel silang minimal 2x2).")
        return
    st.dataframe(
        table.style.format({"Chi-square": "{:.2f}", "p-value": "{:.3g}", "Cramer's V": "{:.3f}"}),
        width="stretch", hide_index=True,
    )
    st.caption(
        f"Dihitung dari {len(df)} baris. Interpretasi Cramer's V: ≈0,1 lemah, ≈0,3 sedang, "
        "≥0,5 kuat."
    )
    st.download_button(
        "Unduh uji chi-square (CSV)", table.to_csv(index=False), "chi_square.csv", "text/csv"
    )


def render_preprocessing(dataset: Dataset, scaler: str) -> None:
    st.header("Preprocessing")
    numeric, categorical = split_columns(dataset.X)
    st.markdown(
        f"- **Numerik** ({len(numeric)}): imputasi median, lalu {scaler}.\n"
        f"- **Kategorikal** ({len(categorical)}): imputasi modus, lalu One-Hot Encoding.\n"
        f"- **Target**: label encoding, kelas: {', '.join(dataset.classes)}.\n\n"
        "Saat eksperimen, seluruh langkah ini di-fit **hanya pada data latih**."
    )

    preprocessor = build_preprocessor(dataset.X, scaler)
    transformed = pd.DataFrame(
        preprocessor.fit_transform(dataset.X), columns=preprocessor.get_feature_names_out()
    )
    st.subheader("Sebelum")
    st.dataframe(dataset.X.head(), width="stretch")
    st.subheader("Sesudah (pratinjau)")
    st.dataframe(transformed.head(), width="stretch")
