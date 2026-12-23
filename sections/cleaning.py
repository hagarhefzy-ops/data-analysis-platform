import streamlit as st
import pandas as pd
import numpy as np

def render_cleaning(data):
    st.header("5. Data Cleaning")

    cleaning_log = []

    st.subheader("5.1 Convert Column Data Types (With Cleaning)")
    all_cols = list(data.columns)

    to_num_cols = st.multiselect(
        "Convert columns to Numeric",
        options=all_cols,
        key="conv_to_num"
    )
    if to_num_cols:
        for col in to_num_cols:
            cleaned_str = data[col].astype("string").str.strip().str.replace(",", "", regex=False)
            extracted = cleaned_str.str.extract(r"([-+]?\d*\.?\d+)")[0]
            data[col] = pd.to_numeric(extracted, errors="coerce")
        st.success(f"Converted to Numeric: {to_num_cols}")
        cleaning_log.append(f"Converted to Numeric: {to_num_cols}")

    text_options = [c for c in all_cols if c not in to_num_cols]
    to_text_cols = st.multiselect(
        "Convert columns to Text",
        options=text_options,
        key="conv_to_text"
    )
    if to_text_cols:
        for col in to_text_cols:
            data[col] = data[col].astype("string").str.strip()
        st.success(f"Converted to Text: {to_text_cols}")
        cleaning_log.append(f"Converted to Text: {to_text_cols}")

    date_options = [c for c in text_options if c not in to_text_cols]
    to_date_cols = st.multiselect(
        "Convert columns to Date:",
        options=date_options,
        key="conv_to_date"
    )
    if to_date_cols:
        for col in to_date_cols:
            cleaned_str = data[col].astype("string").str.strip()
            data[col] = pd.to_datetime(cleaned_str, errors="coerce", format="mixed")
        st.success(f"Converted to Date: {to_date_cols}")
        cleaning_log.append(f"Converted to Date: {to_date_cols}")

    st.subheader("5.2 Standardize Text & Additional Checks")
    clean_option = st.selectbox(
        "Choose Cleaning Check Option:",
        ("Check All Numeric Features", "Check Unique Values of Categorical Columns"),
        index=None,
        placeholder="Select an option...",
        key="clean_option"
    )
    if clean_option == "Check All Numeric Features":
        for col in list(data.select_dtypes(include=np.number).columns):
            data[col] = pd.to_numeric(data[col], errors="coerce")
            st.write(f"{col} : {data[col].dtype}")
        st.write("Done")
    elif clean_option == "Check Unique Values of Categorical Columns":
        for cols in data.columns:
            if data[cols].dtypes == object:
                st.write(f"{cols} : {data[cols].unique()}")
        st.write("Done")

    st.markdown("**Standardize Categorical Text (Case & Strip)**")
    obj_cols_remaining = list(data.select_dtypes(include=["object", "string"]).columns)

    if obj_cols_remaining:
        title_cols = st.multiselect(
            "Title Case",
            options=obj_cols_remaining,
            key="title_case_cols"
        )
        if title_cols:
            for col in title_cols:
                data[col] = (
                    data[col].astype("string")
                    .str.replace("’", "'", regex=False)
                    .str.strip()
                    .str.title()
                    .str.replace("'T", "'t", regex=False)
                    .str.replace("'S", "'s", regex=False)
                )
            cleaning_log.append(f"Applied Strip & Title Case in: {title_cols}")

        lower_options = [c for c in obj_cols_remaining if c not in title_cols]
        lower_cols = st.multiselect(
            "Lower Case",
            options=lower_options,
            key="lower_case_cols"
        )
        if lower_cols:
            for col in lower_cols:
                data[col] = data[col].astype("string").str.strip().str.lower()
            cleaning_log.append(f"Applied Strip & Lower Case in: {lower_cols}")

        upper_options = [c for c in lower_options if c not in lower_cols]
        upper_cols = st.multiselect(
            "Upper Case",
            options=upper_options,
            key="upper_case_cols"
        )
        if upper_cols:
            for col in upper_cols:
                data[col] = data[col].astype("string").str.strip().str.upper()
            cleaning_log.append(f"Applied Strip & Upper Case in: {upper_cols}")

        if title_cols or lower_cols or upper_cols:
            st.success("Text standardization applied successfully!")

    st.markdown("**Replace Invalid / Unknown Values with NaN (Multiple Columns)**")
    target_cols = st.multiselect("Select one or more columns to clean:", list(data.columns), key="target_cols")
    if target_cols:
        unique_union = sorted({str(v) for c in target_cols for v in data[c].dropna().unique()})
        common_defaults = [v for v in ["Unknown", "unknown", "N/A", "Not Specified", "Prefer not to say", "I prefer not to say"] if v in unique_union]
        invalid_vals = st.multiselect(
            "Select values to replace with NaN across selected columns:",
            options=unique_union,
            default=common_defaults,
            key="invalid_vals"
        )
        if invalid_vals:
            for c in target_cols:
                mask = data[c].astype(str).str.strip().isin(invalid_vals)
                data.loc[mask, c] = np.nan
            st.success(f"Replaced {invalid_vals} with NaN in: {target_cols}")
            cleaning_log.append(f"Replaced {invalid_vals} with NaN in: {target_cols}")

    st.subheader("5.3 Duplicate Rows")
    duplicate_count = int(data.duplicated().sum())
    st.write(f"Number of full duplicate rows: **{duplicate_count}**")
    if duplicate_count > 0 and st.checkbox("Remove full duplicate rows", key="remove_duplicates"):
        data = data.drop_duplicates().reset_index(drop=True)
        st.success("Full duplicate rows removed.")
        cleaning_log.append(f"Removed {duplicate_count} full duplicate rows")

    if st.checkbox("Check partial duplicates (ignore ID / specific columns)", key="check_partial_dups"):
        ignore_cols = st.multiselect(
            "Select columns to ignore when checking duplicates:",
            options=list(data.columns),
            key="dup_ignore_cols"
        )
        subset_cols = [c for c in data.columns if c not in ignore_cols]
        if subset_cols:
            partial_dup_count = int(data.duplicated(subset=subset_cols).sum())
            st.write(f"Number of partial duplicate rows: **{partial_dup_count}**")
            if partial_dup_count > 0 and st.checkbox("Remove partial duplicate rows", key="remove_partial_dups"):
                data = data.drop_duplicates(subset=subset_cols).reset_index(drop=True)
                st.success("Partial duplicate rows removed.")
                cleaning_log.append(f"Removed {partial_dup_count} partial duplicate rows (ignored: {ignore_cols})")

    st.subheader("5.4 Outliers, Negatives & Out-of-Range Values")
    numeric_cols = list(data.select_dtypes(include=np.number).columns)
    neg_cols = st.multiselect("Select numeric columns to convert negative values to positive (abs):", options=numeric_cols, key="neg_cols")
    if neg_cols:
        for col in neg_cols:
            data[col] = data[col].abs()
        st.success(f"Converted negative values in {neg_cols} to positive!")
        cleaning_log.append(f"Converted negative values to positive (abs) in: {neg_cols}")

    if numeric_cols and st.checkbox("Filter Out-of-Range Values for Numeric Columns (Keeps NaN)", key="filter_range"):
        range_cols = st.multiselect("Select columns to filter:", numeric_cols, key="range_cols")
        for col in range_cols:
            if data[col].dropna().empty:
                continue
            col_min, col_max = float(data[col].min()), float(data[col].max())
            c1, c2 = st.columns(2)
            min_val = c1.number_input(f"Min ({col}):", value=col_min, key=f"min_{col}")
            max_val = c2.number_input(f"Max ({col}):", value=col_max, key=f"max_{col}")
            data = data[data[col].isna() | ((data[col] >= min_val) & (data[col] <= max_val))].reset_index(drop=True)
            st.success(f"Filtered {col} between {min_val} and {max_val} (kept NaN rows).")
            cleaning_log.append(f"Filtered {col} between {min_val} and {max_val}")

    if numeric_cols:
        outlier_cols = st.multiselect("Select numeric columns to check (IQR Method):", options=numeric_cols, key="outlier_cols")
        if outlier_cols:
            remove_outliers = st.checkbox("Remove detected outliers (Keeps NaN)", key="remove_outliers")
            for col in outlier_cols:
                q1 = data[col].quantile(0.25)
                q3 = data[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound, upper_bound = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outlier_count = int(((data[col] < lower_bound) | (data[col] > upper_bound)).sum())
                st.write(f"**{col}:** {outlier_count} outliers (Allowed range: {lower_bound:.2f} to {upper_bound:.2f})")
                if remove_outliers:
                    data = data[data[col].isna() | ((data[col] >= lower_bound) & (data[col] <= upper_bound))]
            if remove_outliers:
                data = data.reset_index(drop=True)
                st.success("Selected outliers removed using IQR (kept NaN rows).")
                cleaning_log.append(f"Removed IQR outliers in: {outlier_cols}")
    else:
        st.info("No numeric columns available for IQR outlier detection.")

    st.subheader("5.5 Missing Data Handling")
    
    cols_with_nulls = [col for col in data.columns if data[col].isna().sum() > 0]
    num_null_cols = [col for col in cols_with_nulls if pd.api.types.is_numeric_dtype(data[col])]

    mode_cols = st.multiselect("Select columns to replace NaN with Mode:", options=cols_with_nulls, key="pre_mode_cols")
    if mode_cols:
        for col in mode_cols:
            if not data[col].mode().empty:
                data[col] = data[col].fillna(data[col].mode()[0])
        st.success(f"Replaced NaN with Mode in: {mode_cols}")
        cleaning_log.append(f"Replaced NaN with Mode in: {mode_cols}")

    median_options = [col for col in num_null_cols if col not in mode_cols]
    median_cols = st.multiselect("Select numeric columns to replace NaN with Median:", options=median_options, key="pre_median_cols")
    if median_cols:
        for col in median_cols:
            data[col] = data[col].fillna(data[col].median())
        st.success(f"Replaced NaN with Median in: {median_cols}")
        cleaning_log.append(f"Replaced NaN with Median in: {median_cols}")

    mean_options = [col for col in median_options if col not in median_cols]
    mean_cols = st.multiselect("Select numeric columns to replace NaN with Mean:", options=mean_options, key="pre_mean_cols")
    if mean_cols:
        for col in mean_cols:
            data[col] = data[col].fillna(data[col].mean())
        st.success(f"Replaced NaN with Mean in: {mean_cols}")
        cleaning_log.append(f"Replaced NaN with Mean in: {mean_cols}")

    cols_to_drop = st.multiselect("Select columns to drop:", options=list(data.columns), key="pre_cols_to_drop")
    if cols_to_drop:
        data = data.drop(columns=cols_to_drop)
        st.success(f"Dropped columns: {cols_to_drop}")
        cleaning_log.append(f"Dropped columns: {cols_to_drop}")

    cols_to_check = st.multiselect("Select columns to drop rows with NaN values:", options=list(data.columns), key="pre_cols_dropna")
    if cols_to_check:
        data = data.dropna(subset=cols_to_check).reset_index(drop=True)
        st.success(f"Rows with NaN in {cols_to_check} dropped!")
        cleaning_log.append(f"Dropped rows with NaN in: {cols_to_check}")

    if st.checkbox("Show Missing Values", key="pre_show_missing"):
            st.write(data.isna().sum())    

    # Save cleaning log to session state
    st.session_state["cleaning_log"] = cleaning_log

    if st.checkbox("Show Dataset After Cleaning", key="show_cleaned_data"):
        st.dataframe(data.head(10), use_container_width=True)
    st.write(f"Current shape: {data.shape[0]} rows × {data.shape[1]} columns")

    return data