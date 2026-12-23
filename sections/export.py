import io
import streamlit as st
import pandas as pd
import numpy as np
from fpdf import FPDF


def build_quality_summary(data):
    total_rows, total_cols = data.shape
    total_cells = total_rows * total_cols
    total_missing = int(data.isna().sum().sum())
    duplicate_rows = int(data.duplicated().sum())

    completeness_pct = ((total_cells - total_missing) / total_cells * 100) if total_cells > 0 else 100.0
    uniqueness_pct = ((total_rows - duplicate_rows) / total_rows * 100) if total_rows > 0 else 100.0
    quality_score = round((completeness_pct * 0.7) + (uniqueness_pct * 0.3), 2)

    quality_df = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Missing Count": data.isna().sum().values,
        "Missing %": ((data.isna().sum() / total_rows) * 100).round(2).values if total_rows > 0 else 0,
        "Unique Values": data.nunique(dropna=True).values,
    })

    return quality_score, completeness_pct, uniqueness_pct, total_missing, duplicate_rows, quality_df


def create_pdf_bytes(report_text):
    pdf = FPDF(orientation="L", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Courier", size=8)

    safe_text = report_text.encode("latin-1", "replace").decode("latin-1")
    for line in safe_text.splitlines():
        if line.strip() == "":
            pdf.ln(4.5)
        else:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 4.5, text=line, new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


def render_export(data, filename):
    st.session_state["processed_data"] = data
    st.header("9. Export & Download")
    st.write(f"Final Dataset Shape: **{data.shape[0]} rows × {data.shape[1]} columns**")

    base_filename = filename.rsplit(".", 1)[0]

    st.subheader("Download Cleaned Dataset")
    col1, col2 = st.columns(2)

    with col1:
        csv_data = data.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download as CSV",
            data=csv_data,
            file_name=f"cleaned_{base_filename}.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        if st.button("Prepare Excel File (.xlsx)", use_container_width=True):
            with st.spinner("Generating Excel file, please wait..."):
                excel_buffer = io.BytesIO()
                with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                    data.to_excel(writer, index=False, sheet_name="Cleaned_Data")
                st.download_button(
                    label="Click to Download Excel (.xlsx)",
                    data=excel_buffer.getvalue(),
                    file_name=f"cleaned_{base_filename}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )

    st.divider()

    st.subheader("Automatic Data Quality Report")
    (
        quality_score,
        completeness_pct,
        uniqueness_pct,
        total_missing,
        duplicate_rows,
        quality_df
    ) = build_quality_summary(data)

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Data Quality Score", f"{quality_score}%")
    q2.metric("Completeness", f"{completeness_pct:.2f}%")
    q3.metric("Missing Values", f"{total_missing:,}")
    q4.metric("Duplicate Rows", f"{duplicate_rows:,}")

    with st.expander("View Column-by-Column Quality Table", expanded=True):
        st.dataframe(quality_df, use_container_width=True, hide_index=True)

    st.subheader("Export Analysis Report")
    stats_text = (
        data.describe().round(3).to_string()
        if not data.select_dtypes(include=[np.number]).empty
        else "No numeric columns."
    )

    prep_lines = []
    for entry in st.session_state.get("applied_type_conversions", []):
        prep_lines.append(f"  - Type converted: {entry['column']} ({entry['from']} -> {entry['to']})")
    for entry in st.session_state.get("applied_filters", []):
        prep_lines.append(f"  - Filter applied: {entry}")
    for entry in st.session_state.get("cleaning_log", []):
        prep_lines.append(f"  - Cleaning: {entry}")
    for entry in st.session_state.get("eda_log", []):
        prep_lines.append(f"  - EDA: {entry}")
    for entry in st.session_state.get("viz_log", []):
        prep_lines.append(f"  - Visualization: {entry}")
    for entry in st.session_state.get("preprocessing_log", []):
        prep_lines.append(f"  - Preprocessing: {entry}")
    prep_text = "\n".join(prep_lines) if prep_lines else "  (none)"

    report_text = (
        "Automated Data Analysis & Quality Report\n"
        "========================================\n"
        f"File Name: {filename}\n"
        f"Final Shape: {data.shape[0]} rows x {data.shape[1]} columns\n"
        f"Overall Data Quality Score: {quality_score}%\n"
        f"Completeness: {completeness_pct:.2f}%\n"
        f"Uniqueness (No Duplicates): {uniqueness_pct:.2f}%\n"
        f"Total Missing Values Remaining: {total_missing}\n"
        f"Duplicate Rows Remaining: {duplicate_rows}\n\n"
        "Analysis & Preparation Log:\n"
        "----------------------------------------\n"
        f"{prep_text}\n\n"
        "Column-by-Column Quality Summary:\n"
        "----------------------------------------\n"
        f"{quality_df.to_string(index=False)}\n\n"
        "Descriptive Statistics (Numerical Columns):\n"
        "----------------------------------------\n"
        f"{stats_text}\n"
    )

    with st.expander("Preview Full Report"):
        st.text(report_text)

    r1, r2 = st.columns(2)
    with r1:
        st.download_button(
            label="Download Report (TXT)",
            data=report_text.encode("utf-8"),
            file_name=f"report_{base_filename}.txt",
            mime="text/plain",
            use_container_width=True
        )

    with r2:
        pdf_bytes = create_pdf_bytes(report_text)
        st.download_button(
            label="Download Report (PDF)",
            data=pdf_bytes,
            file_name=f"report_{base_filename}.pdf",
            mime="application/pdf",
            use_container_width=True
        )