import numpy as np
import pandas as pd
import streamlit as st

NULL_TOKENS = {"", "na", "n/a", "#n/a", "nan", "null", "none", "nil", "-", "--", "?"}
TRUE_TOKENS = {"true", "yes", "y", "t"}
FALSE_TOKENS = {"false", "no", "n", "f"}


def _extract_numeric(series):
    cleaned = series.str.replace(",", "", regex=False)
    extracted = cleaned.str.extract(r"([-+]?\d*\.?\d+)")[0]
    return pd.to_numeric(extracted, errors="coerce")


def detect_column_types(df, threshold=0.9):
    results = []
    for col in df.columns:
        s = df[col]
        current_dtype = str(s.dtype)
        detected, target, confidence, unparseable = "Keep as is", None, 100.0, 0

        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            clean = s.astype("string").str.strip()
            clean = clean.mask(clean.str.lower().isin(NULL_TOKENS))
            nn = clean.dropna()

            if len(nn) > 0:
                low = nn.str.lower()
                is_bool = low.isin(TRUE_TOKENS | FALSE_TOKENS)
                if is_bool.mean() >= threshold and low[is_bool].isin(TRUE_TOKENS).any() and low[is_bool].isin(FALSE_TOKENS).any():
                    detected, target = "Boolean", "boolean"
                    confidence = round(is_bool.mean() * 100, 1)
                    unparseable = int((~is_bool).sum())
                else:
                    num = _extract_numeric(nn)
                    if num.notna().mean() >= threshold:
                        detected, target = "Numeric", "float64"
                        confidence = round(num.notna().mean() * 100, 1)
                        unparseable = int(num.isna().sum())
                    else:
                        dt = pd.to_datetime(nn, errors="coerce", format="mixed")
                        if dt.notna().mean() >= threshold:
                            detected, target = "Datetime", "datetime64"
                            confidence = round(dt.notna().mean() * 100, 1)
                            unparseable = int(dt.isna().sum())

        results.append({
            "Column": str(col),
            "Current Dtype": current_dtype,
            "Detected Type": detected,
            "Suggested Dtype": target or "no change",
            "Confidence %": confidence,
            "Unparseable": unparseable,
            "__target": target,
            "__raw_col": col,
        })
    return results


def column_kinds(df):
    boolean = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
    datetime = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    numeric = [c for c in df.select_dtypes(include=["number"]).columns if c not in boolean]
    taken = set(numeric) | set(boolean) | set(datetime)
    categorical = [c for c in df.columns if c not in taken]
    return numeric, categorical, datetime, boolean


def render_type_detection(data):
    st.header("3. Automatic Data Type Detection")
    st.session_state["applied_type_conversions"] = []

    threshold_pct = st.slider("Minimum match threshold (%)", 80, 100, 90, key="type_threshold")
    results = detect_column_types(data, threshold_pct / 100)

    display_df = pd.DataFrame(results).drop(columns=["__target", "__raw_col"])
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    convertible = {r["__raw_col"]: r["__target"] for r in results if r["__target"] is not None}
    if not convertible:
        st.info("All columns already have suitable data types.")
        return data

    st.write(f"**{len(convertible)}** column(s) can be converted to a more suitable type.")
    if not st.checkbox("Apply suggested conversions", value=False, key="type_apply"):
        return data

    chosen = st.multiselect("Columns to convert:", list(convertible.keys()), placeholder="Select columns...", key="type_cols")
    if not chosen:
        return data

    out = data.copy()
    conv_log = []
    for col in chosen:
        before = str(out[col].dtype)
        target = convertible[col]
        clean = out[col].astype("string").str.strip()
        clean = clean.mask(clean.str.lower().isin(NULL_TOKENS))
        if target == "boolean":
            low = clean.str.lower()
            out[col] = np.where(low.isin(TRUE_TOKENS), True, np.where(low.isin(FALSE_TOKENS), False, pd.NA))
            out[col] = out[col].astype("boolean")
        elif target == "float64":
            out[col] = _extract_numeric(clean)
        elif target == "datetime64":
            out[col] = pd.to_datetime(clean, errors="coerce", format="mixed")
        conv_log.append({"column": str(col), "from": before, "to": str(out[col].dtype)})

    st.session_state["applied_type_conversions"] = conv_log
    st.success(f"Converted: {', '.join(map(str, chosen))}")
    return out