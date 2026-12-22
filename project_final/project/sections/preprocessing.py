import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

def render_preprocessing(data):
    st.header("6. Data Preprocessing")

    st.subheader("6.1 Categorical Encoding (One-Hot & Label Encoding)")
    cat_features = list(data.select_dtypes(include=["object", "category", "string"]).columns)

    st.markdown("**Nominal Data (One-Hot Encoding)**")
    one_hot_enc = st.multiselect("Select nominal categorical columns:", options=cat_features, key="one_hot_cols")
    if one_hot_enc:
        data = pd.get_dummies(data, columns=one_hot_enc)
        st.write(data.head())

    st.markdown("**Ordinal / Binary Data (Label Encoding)**")
    label_encoder = LabelEncoder()
    label_options = [col for col in cat_features if col not in one_hot_enc]
    label_enc = st.multiselect("Select ordinal categorical columns:", options=label_options, key="label_enc_cols")
    if label_enc:
        for cols in label_enc:
            data[cols] = label_encoder.fit_transform(data[cols].astype(str))
        st.write(data.head())

    st.subheader("6.2 Feature Scaling (StandardScaler & MinMaxScaler)")
    scale_method = st.radio(
        "Select scaling method:",
        ["StandardScaler", "MinMaxScaler"],
        horizontal=True,
        index=None,
        key="scale_method"
    )
    scale_options = list(data.select_dtypes(include=[np.number]).columns)
    scale_cols = st.multiselect("Select numeric columns to scale:", options=scale_options, key="scale_cols")
    if scale_method is not None and scale_cols:
        scaler = StandardScaler() if scale_method == "StandardScaler" else MinMaxScaler()
        data[scale_cols] = scaler.fit_transform(data[scale_cols])
        st.success(f"Applied {scale_method} to: {scale_cols}")
        st.write(data[scale_cols].head())

    return data