
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# =====================================
# KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="Prediksi Wisman Kalbar",
    layout="wide"
)

st.title("Dashboard Prediksi Kunjungan Wisatawan Mancanegara - Kalimantan Barat")
st.caption("Model: XGBoost Regressor | Data: 2020-2025")

# Lokasi folder aplikasi
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# =====================================
# CEK FILE
# =====================================

file_wajib = [
    "data_bersih.csv",
    "prediksi_data_uji.csv",
    "prediksi_2026.csv",
    "feature_importance.csv",
    "metrik.json",
    "model_xgboost.pkl",
    "scaler_minmax.pkl",
    "encoder_info.pkl"
]

file_hilang = [
    f for f in file_wajib
    if not os.path.exists(os.path.join(OUTPUT_DIR, f))
]

if file_hilang:
    st.error("Beberapa file tidak ditemukan di folder output:")
    for f in file_hilang:
        st.write(f"- {f}")

    st.info("Upload file tersebut ke repository GitHub pada folder output.")
    st.stop()

# =====================================
# MEMUAT DATA
# =====================================

@st.cache_data
def muat():

    bersih = pd.read_csv(
        os.path.join(OUTPUT_DIR, "data_bersih.csv"),
        parse_dates=["Periode"]
    )

    uji = pd.read_csv(
        os.path.join(OUTPUT_DIR, "prediksi_data_uji.csv"),
        parse_dates=["Periode"]
    )

    fc = pd.read_csv(
        os.path.join(OUTPUT_DIR, "prediksi_2026.csv"),
        parse_dates=["Periode"]
    )

    imp = pd.read_csv(
        os.path.join(OUTPUT_DIR, "feature_importance.csv"),
        index_col=0
    )

    with open(
        os.path.join(OUTPUT_DIR, "metrik.json"),
        encoding="utf-8"
    ) as f:
        metrik = pd.DataFrame(
            json.load(f)
        ).set_index("Model")

    return bersih, uji, fc, imp, metrik


@st.cache_resource
def muat_model():

    model = joblib.load(
        os.path.join(OUTPUT_DIR, "model_xgboost.pkl")
    )

    scaler = joblib.load(
        os.path.join(OUTPUT_DIR, "scaler_minmax.pkl")
    )

    info = joblib.load(
        os.path.join(OUTPUT_DIR, "encoder_info.pkl")
    )

    return model, scaler, info
