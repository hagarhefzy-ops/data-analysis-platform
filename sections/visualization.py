import streamlit as st
import numpy as np
import plotly.express as px

def render_visualization(data):
    st.header("7. Visualization")
    viz_log = []

    viz_choice = st.selectbox(
        "Choose chart type:",
        ["Histogram", "Bar Chart", "Pie Chart", "Box Plot", "Scatter Plot", "Line Chart", "Correlation Heatmap"],
        index=None,
        placeholder="Select a chart type...",
        key="viz_choice"
    )
    num_cols_current = list(data.select_dtypes(include=[np.number]).columns)
    all_cols_current = list(data.columns)
    fig = None

    if viz_choice == "Histogram" and num_cols_current:
        col = st.selectbox("Select column:", num_cols_current, index=None, placeholder="Select a column...", key="viz_hist_col")
        if col is not None:
            fig = px.histogram(data, x=col, title=f"Histogram of {col}")
            viz_log.append(f"Histogram for '{col}'")
    elif viz_choice == "Bar Chart" and all_cols_current:
        col = st.selectbox("Select category column:", all_cols_current, index=None, placeholder="Select a column...", key="viz_bar_col")
        if col is not None:
            split_multi = st.checkbox("Split multi-value cells by ';' (e.g. Languages)", key="viz_bar_split")
            series = data[col].dropna().astype(str)
            if split_multi:
                series = series.str.split(";").explode().str.strip()
            counts = series.value_counts().head(30).reset_index()
            counts.columns = [col, "Count"]
            fig = px.bar(counts, x=col, y="Count", title=f"Count by {col}")
            viz_log.append(f"Bar Chart for '{col}'" + (" (split by ';')" if split_multi else ""))
    elif viz_choice == "Pie Chart" and all_cols_current:
        col = st.selectbox("Select category column:", all_cols_current, index=None, placeholder="Select a column...", key="viz_pie_col")
        if col is not None:
            split_multi = st.checkbox("Split multi-value cells by ';' (e.g. Languages)", key="viz_pie_split")
            series = data[col].dropna().astype(str)
            if split_multi:
                series = series.str.split(";").explode().str.strip()
            counts = series.value_counts().head(20).reset_index()
            counts.columns = [col, "Count"]
            fig = px.pie(counts, names=col, values="Count", title=f"Share by {col}")
            viz_log.append(f"Pie Chart for '{col}'" + (" (split by ';')" if split_multi else ""))
    elif viz_choice == "Box Plot" and num_cols_current:
        col = st.selectbox("Select numeric column:", num_cols_current, index=None, placeholder="Select a column...", key="viz_box_col")
        if col is not None:
            fig = px.box(data, y=col, title=f"Box Plot of {col}")
            viz_log.append(f"Box Plot for '{col}'")
    elif viz_choice == "Scatter Plot" and len(num_cols_current) >= 2:
        x = st.selectbox("Select X column:", num_cols_current, index=None, placeholder="Select X...", key="viz_scatter_x")
        y = st.selectbox("Select Y column:", [c for c in num_cols_current if c != x], index=None, placeholder="Select Y...", key="viz_scatter_y")
        if x is not None and y is not None:
            fig = px.scatter(data, x=x, y=y, title=f"{y} vs {x}")
            viz_log.append(f"Scatter Plot: '{y}' vs '{x}'")
    elif viz_choice == "Line Chart" and num_cols_current:
        x = st.selectbox("Select X column:", all_cols_current, index=None, placeholder="Select X...", key="viz_line_x")
        y = st.selectbox("Select numeric Y column:", num_cols_current, index=None, placeholder="Select Y...", key="viz_line_y")
        if x is not None and y is not None:
            fig = px.line(data, x=x, y=y, title=f"{y} by {x}")
            viz_log.append(f"Line Chart: '{y}' by '{x}'")
    elif viz_choice == "Correlation Heatmap" and len(num_cols_current) >= 2:
        cols = st.multiselect("Select numeric columns:", num_cols_current, key="viz_heat_cols")
        if len(cols) >= 2:
            fig = px.imshow(data[cols].corr(), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation Heatmap")
            viz_log.append(f"Correlation Heatmap for: {cols}")

    st.session_state["viz_log"] = viz_log

    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Tip: Hover over the chart and click the camera icon in the top-right corner to save it as PNG.")
        st.download_button(
            label="Download chart as HTML (Interactive)",
            data=fig.to_html(full_html=True, include_plotlyjs="cdn"),
            file_name=f"{viz_choice.lower().replace(' ', '_')}.html",
            mime="text/html"
        )