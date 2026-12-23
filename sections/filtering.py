import numpy as np
import pandas as pd
import streamlit as st

MAX_CHOICES = 200


def _reset_filters():
    for k in [k for k in st.session_state.keys() if str(k).startswith("flt_")]:
        del st.session_state[k]


def render_filtering(data):
    st.header("4. Advanced Interactive Filtering")
    st.session_state["applied_filters"] = []

    n_total = len(data)
    if n_total == 0 or data.shape[1] == 0:
        st.info("There is no data to filter.")
        return data

    search = st.text_input("Search across all columns:", key="flt_search", placeholder="Type text to filter rows...")
    selected_cols = st.multiselect("Choose columns to filter on:", list(data.columns), key="flt_cols", placeholder="Select columns...")

    mask = np.ones(n_total, dtype=bool)
    active = False

    if search.strip():
        s_mask = np.zeros(n_total, dtype=bool)
        for col in data.columns:
            s_mask |= data[col].astype("string").str.contains(search.strip(), case=False, regex=False, na=False).to_numpy(dtype=bool)
        mask &= s_mask
        active = True

    for col in selected_cols:
        s = data[col]
        with st.container(border=True):
            st.markdown(f"**{col}** (`{s.dtype}`)")
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                vals = pd.to_numeric(s, errors="coerce")
                if vals.dropna().empty:
                    continue
                lo, hi = float(vals.min()), float(vals.max())
                if lo == hi:
                    st.caption(f"All values equal {lo:g}")
                    continue
                a, b = st.slider(f"Range for {col}", lo, hi, (lo, hi), key=f"flt_{col}_num")
                if (a, b) != (lo, hi):
                    mask &= ((vals >= a) & (vals <= b)).fillna(False).to_numpy(dtype=bool)
                    active = True
            elif pd.api.types.is_datetime64_any_dtype(s):
                vals = s.dropna()
                if vals.empty:
                    continue
                lo, hi = vals.min().date(), vals.max().date()
                picked = st.date_input(f"Date range for {col}", value=(lo, hi), min_value=lo, max_value=hi, key=f"flt_{col}_date")
                if isinstance(picked, (tuple, list)) and len(picked) == 2 and (picked[0], picked[1]) != (lo, hi):
                    start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1]) + pd.Timedelta(days=1)
                    mask &= ((s >= start) & (s < end)).fillna(False).to_numpy(dtype=bool)
                    active = True
            elif s.nunique(dropna=True) <= MAX_CHOICES:
                options = list(s.dropna().unique())
                chosen = st.multiselect(f"Values for {col}", options, placeholder="All values", key=f"flt_{col}_cat")
                if chosen:
                    mask &= s.isin(chosen).to_numpy(dtype=bool)
                    active = True
            else:
                q = st.text_input(f"Contains text in {col}", placeholder="Leave empty for no filter", key=f"flt_{col}_txt")
                if q:
                    mask &= s.astype("string").str.contains(q, case=False, regex=False, na=False).to_numpy(dtype=bool)
                    active = True

    if not active:
        st.caption(f"No active filters - all {n_total:,} rows are shown.")
        return data

    filtered = data.loc[mask]
    kept = len(filtered)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows kept", f"{kept:,}")
    c2.metric("Rows removed", f"{n_total - kept:,}")
    c3.metric("Share kept", f"{kept / n_total * 100:.1f}%")

    with st.expander("Preview filtered rows"):
        st.dataframe(filtered.head(100), use_container_width=True)

    b1, b2 = st.columns(2)
    b1.download_button("Download filtered data (CSV)", filtered.to_csv(index=False).encode("utf-8"), file_name="filtered_data.csv", mime="text/csv", use_container_width=True)
    b2.button("Reset all filters", on_click=_reset_filters, use_container_width=True)

    if kept == 0:
        st.warning("No rows match the selected filters.")
        return data

    if st.checkbox("Use filtered data in all sections below", value=False, key="flt_apply"):
        st.info(f"Filtered dataset active: {kept:,} of {n_total:,} rows.")
        st.session_state["applied_filters"] = [f"Kept {kept:,} of {n_total:,} rows"]
        return filtered.reset_index(drop=True)
    return data