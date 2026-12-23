import streamlit as st
import pandas as pd
import plotly.express as px
from sections.type_detection import column_kinds

def render_dashboard(data):
    st.header("1. Dashboard")

    total_rows, total_cols = data.shape
    total_missing = int(data.isnull().sum().sum())
    missing_pct = round((total_missing / (total_rows * total_cols)) * 100, 2) if (total_rows * total_cols) > 0 else 0
    duplicate_rows = int(data.duplicated().sum())

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Rows", f"{total_rows:,}")
    kpi2.metric("Total Columns", total_cols)
    kpi3.metric("Missing Values", f"{total_missing:,} ({missing_pct}%)")
    kpi4.metric("Duplicate Rows", f"{duplicate_rows:,}")

    num_cols, cat_cols, dt_cols, bool_cols = column_kinds(data)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        type_counts = pd.DataFrame({
            "Type": ["Numerical", "Categorical", "Datetime", "Boolean"],
            "Count": [len(num_cols), len(cat_cols), len(dt_cols), len(bool_cols)]
        })
        type_counts = type_counts[type_counts["Count"] > 0]
        fig_types = px.pie(type_counts, names="Type", values="Count", title="Column Types Distribution", hole=0.4)
        st.plotly_chart(fig_types, use_container_width=True)

    with chart_col2:
        missing_series = data.isnull().sum()
        missing_series = missing_series[missing_series > 0].sort_values(ascending=False).head(10)
        if not missing_series.empty:
            missing_df = missing_series.reset_index()
            missing_df.columns = ["Column", "Missing Count"]
            fig_missing = px.bar(missing_df, x="Column", y="Missing Count", title="Top Columns with Missing Values")
            st.plotly_chart(fig_missing, use_container_width=True)
        else:
            st.info("Great! No missing values found in this dataset.")