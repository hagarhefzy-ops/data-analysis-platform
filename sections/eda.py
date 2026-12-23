import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

def render_eda(data):
    st.header("6. Exploratory Data Analysis")
    eda_num_cols = list(data.select_dtypes(include=[np.number]).columns)
    eda_log = []

    st.subheader("6.1 Descriptive Statistics")
    if eda_num_cols:
        stat_cols = st.multiselect("Select numeric columns:", options=eda_num_cols, key="eda_stat_cols")
        if stat_cols:
            stats_df = pd.DataFrame({
                "Mean": data[stat_cols].mean(),
                "Median": data[stat_cols].median(),
                "Mode": pd.Series({c: (data[c].mode().iloc[0] if not data[c].mode().empty else np.nan) for c in stat_cols}),
                "Std": data[stat_cols].std(),
                "Variance": data[stat_cols].var(),
                "Min": data[stat_cols].min(),
                "Max": data[stat_cols].max(),
                "Skewness": data[stat_cols].skew(),
                "Kurtosis": data[stat_cols].kurt(),
            }).round(3)
            st.dataframe(stats_df, use_container_width=True)
            eda_log.append(f"Descriptive statistics computed for: {stat_cols}")
    else:
        st.info("No numeric columns available for descriptive statistics.")

    st.subheader("6.2 Frequency Distribution")
    if len(data.columns) > 0:
        freq_col = st.selectbox("Select a column:", list(data.columns), index=None, placeholder="Select a column...", key="eda_freq_col")
        if freq_col is not None:
            s = data[freq_col]
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > 20:
                n_bins = st.slider("Number of bins:", 3, 30, 10, key="eda_freq_bins")
                s = pd.cut(s, bins=n_bins).astype(str)
            freq_df = s.value_counts(dropna=False).reset_index()
            freq_df.columns = ["Value", "Count"]
            freq_df["Value"] = freq_df["Value"].astype(str)
            freq_df["Percentage %"] = (freq_df["Count"] / len(s) * 100).round(2)
            fc1, fc2 = st.columns([1, 2])
            with fc1:
                st.dataframe(freq_df, use_container_width=True)
            with fc2:
                fig_freq = px.bar(freq_df.head(30), x="Value", y="Count", title=f"Frequency of {freq_col}")
                st.plotly_chart(fig_freq, use_container_width=True)
            eda_log.append(f"Frequency distribution analyzed for: {freq_col}")

    st.subheader("6.3 Group-By Aggregation")
    group_candidates = [c for c in data.columns if data[c].nunique() <= 300]
    if group_candidates and eda_num_cols:
        group_col = st.selectbox("Group by:", group_candidates, index=None, placeholder="Select a column to group by...", key="eda_group_col")
        agg_options = [c for c in eda_num_cols if c != group_col] if group_col is not None else eda_num_cols
        agg_cols = st.multiselect("Numeric columns to aggregate:", agg_options, key="eda_agg_cols")
        agg_funcs = st.multiselect("Aggregation functions:", ["mean", "median", "min", "max", "sum", "count", "std"], key="eda_agg_funcs")
        if group_col is not None and agg_cols and agg_funcs:
            grouped = data.groupby(group_col)[agg_cols].agg(agg_funcs)
            grouped.columns = [f"{a}_{b}" for a, b in grouped.columns]
            st.dataframe(grouped.round(3), use_container_width=True)
            eda_log.append(f"Group-by on '{group_col}' aggregating {agg_cols} with {agg_funcs}")
    else:
        st.info("Group-by needs at least one numeric column and one column with 300 or fewer unique values.")

    st.subheader("6.4 Correlation Analysis")
    if len(eda_num_cols) >= 2:
        corr_method = st.radio("Correlation method:", ["pearson", "spearman", "kendall"], horizontal=True, index=None, key="eda_corr_method")
        corr_cols = st.multiselect("Select numeric columns:", options=eda_num_cols, key="eda_corr_cols")
        if corr_method is not None and len(corr_cols) >= 2:
            corr = data[corr_cols].corr(method=corr_method)
            st.dataframe(corr.round(2), use_container_width=True)
            pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().reset_index()
            pairs.columns = ["Feature 1", "Feature 2", "Correlation"]
            pairs["Abs"] = pairs["Correlation"].abs()
            pairs = pairs.sort_values("Abs", ascending=False).drop(columns="Abs").head(10).round(3)
            st.markdown("**Top 10 strongest correlated pairs:**")
            st.dataframe(pairs, use_container_width=True, hide_index=True)
            eda_log.append(f"Correlation ({corr_method}) analyzed for: {corr_cols}")
        elif len(corr_cols) == 1:
            st.warning("Please select at least 2 numeric columns.")
    else:
        st.info("At least 2 numeric columns are needed for correlation analysis.")

    st.subheader("6.5 Cross-Tabulation (Compare Two Categorical Columns)")
    cat_candidates = [c for c in data.columns if data[c].nunique(dropna=True) <= 300]
    if len(cat_candidates) >= 2:
        ct1, ct2 = st.columns(2)
        row_col = ct1.selectbox("Row column:", cat_candidates, index=None, placeholder="Select row column...", key="eda_ct_row")
        col_col = ct2.selectbox("Column column:", [c for c in cat_candidates if c != row_col], index=None, placeholder="Select column...", key="eda_ct_col")
        if row_col is not None and col_col is not None:
            norm_mode = st.radio("Display values as:", ["Counts", "Row %", "Column %"], horizontal=True, key="eda_ct_norm")
            norm = False if norm_mode == "Counts" else ("index" if norm_mode == "Row %" else "columns")
            ct = pd.crosstab(data[row_col], data[col_col], normalize=norm)
            if norm:
                ct = (ct * 100).round(2)
            st.dataframe(ct, use_container_width=True)
            eda_log.append(f"Cross-tabulation: '{row_col}' vs '{col_col}' ({norm_mode})")

    st.session_state["eda_log"] = eda_log