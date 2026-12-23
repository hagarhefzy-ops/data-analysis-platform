import streamlit as st
import pandas as pd

from sections.type_detection import render_type_detection
from sections.filtering import render_filtering
from sections.dashboard import render_dashboard
from sections.explorer import render_explorer
from sections.cleaning import render_cleaning
from sections.preprocessing import render_preprocessing
from sections.eda import render_eda
from sections.visualization import render_visualization
from sections.export import render_export

st.set_page_config(
    page_title="Automated Data Analysis & Visualization Platform",
    layout="wide"
)

KEEP_KEYS = {"uploaded_file", "raw_data", "file_id", "selected_sheet"}


def clear_widget_state():
    for k in list(st.session_state.keys()):
        if k not in KEEP_KEYS:
            del st.session_state[k]


def reset_all():
    clear_widget_state()
    st.session_state.pop("processed_data", None)


st.title("Automated Data Analysis & Visualization Platform")
st.subheader("Complete Model Lifecycle")

uploaded_file = st.file_uploader(
    "Upload your CSV or Excel file",
    type=["csv", "xlsx", "xls"],
    key="uploaded_file"
)

if uploaded_file is not None:
    try:
        file_name = uploaded_file.name.lower()
        selected_sheet = None

        if file_name.endswith((".xlsx", ".xls")):
            excel_file = pd.ExcelFile(uploaded_file)
            if len(excel_file.sheet_names) > 1:
                selected_sheet = st.selectbox("Select Excel Sheet:", excel_file.sheet_names, key="selected_sheet")
            else:
                selected_sheet = excel_file.sheet_names[0]

        file_id = f"{uploaded_file.name}_{uploaded_file.size}_{selected_sheet}"

        if st.session_state.get("file_id") != file_id:
            clear_widget_state()
            if file_name.endswith(".csv"):
                st.session_state["raw_data"] = pd.read_csv(uploaded_file)
            else:
                st.session_state["raw_data"] = pd.read_excel(uploaded_file, sheet_name=selected_sheet)
            st.session_state["file_id"] = file_id

        data = st.session_state["raw_data"].copy()

        top_c1, top_c2 = st.columns([5, 1])
        with top_c1:
            st.success(f"File '{uploaded_file.name}' Successfully Loaded!")
        with top_c2:
            st.button("Reset All", on_click=reset_all, use_container_width=True)    

        st.divider()
        render_dashboard(data)
        st.divider()
        render_explorer(data)
        st.divider()
        data = render_type_detection(data)
        st.divider()
        data = render_filtering(data)
        st.divider()
        data = render_cleaning(data)
        st.divider()
        render_eda(data)
        st.divider()
        render_visualization(data)
        st.divider()
        data = render_preprocessing(data)
        st.divider()
        render_export(data, uploaded_file.name)

    except Exception as e:
        st.error(f"Error loading or processing file: {e}")

else:
    for _k in ("raw_data", "file_id", "processed_data", "selected_sheet"):
        st.session_state.pop(_k, None)
    st.warning("Please upload a CSV or Excel file to proceed.")