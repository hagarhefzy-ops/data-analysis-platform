import streamlit as st
import pandas as pd
from sections.type_detection import column_kinds

def render_explorer(data):
    st.header("2. Data Explorer")
    num_cols, cat_cols, dt_cols, bool_cols = column_kinds(data)

    if st.checkbox("Preview Dataset", key="preview_dataset"):
        preview_mode = st.radio(
            "Select Preview Mode:",
            ("Head (First 5)", "Tail (Last 5)", "Custom Rows"),
            horizontal=True,
            index=None,
            key="preview_mode"
        )
        if preview_mode == "Head (First 5)":
            st.dataframe(data.head(), use_container_width=True)
        elif preview_mode == "Tail (Last 5)":
            st.dataframe(data.tail(), use_container_width=True)
        elif preview_mode == "Custom Rows":
            number = st.slider("Select No of Rows", 1, max(1, len(data)), min(10, len(data)), key="preview_rows")
            st.dataframe(data.head(number), use_container_width=True)

    if st.checkbox("Show All Data", key="show_all_data"):
        st.dataframe(data, use_container_width=True)

    if st.checkbox("Show Dimensions", key="show_dimensions"):
        st.write(f"**Rows:** {data.shape[0]} | **Columns:** {data.shape[1]}")

    if st.checkbox("Show Column Names & Data Types", key="show_col_names"):
        col_info = pd.DataFrame({
            "Column Name": data.columns,
            "Data Type": data.dtypes.astype(str).values,
            "Non-Null Count": data.notnull().sum().values
        })
        st.dataframe(col_info, use_container_width=True)

    if st.checkbox("Show Numerical & Categorical Columns", key="show_num_cat"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.subheader(f"Numerical Columns ({len(num_cols)})")
            st.write(num_cols)
        with c2:
            st.subheader(f"Categorical Columns ({len(cat_cols)})")
            st.write(cat_cols)
        with c3:
            st.subheader(f"Datetime Columns ({len(dt_cols)})")
            st.write(dt_cols)
        with c4:
            st.subheader(f"Boolean Columns ({len(bool_cols)})")
            st.write(bool_cols)

    if st.checkbox("Show Summary (Describe)", key="show_describe"):
        desc_option = st.radio(
            "Describe Scope:",
            ("Numerical Only", "All Columns"),
            horizontal=True,
            index=None,
            key="desc_option"
        )
        if desc_option == "Numerical Only":
            st.dataframe(data.describe(), use_container_width=True)
        elif desc_option == "All Columns":
            st.dataframe(data.describe(include="all"), use_container_width=True)