import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Wisman Kalbar", layout="wide")
st.title("Dashboard Prediksi Kunjungan Wisatawan Mancanegara - Kalimantan Barat")
st.caption("Model: XGBoost Regressor | Data: 2020-2025")

@st.cache_data
def muat():
    bersih = pd.read_csv("output/data_bersih.csv", parse_dates=["Periode"])
    uji = pd.read_csv("output/prediksi_data_uji.csv", parse_dates=["Periode"])
    fc = pd.read_csv("output/prediksi_2026.csv", parse_dates=["Periode"])
    imp = pd.read_csv("output/feature_importance.csv", index_col=0)
    with open("output/metrik.json") as f:
        metrik = pd.DataFrame(json.load(f)).set_index("Model")
    return bersih, uji, fc, imp, metrik

@st.cache_resource
def muat_model():
    return (joblib.load("output/model_xgboost.pkl"), joblib.load("output/scaler_minmax.pkl"),
            joblib.load("output/encoder_info.pkl"))

bersih, uji, fc, imp, metrik = muat()
model, scaler, info = muat_model()

tab1, tab2, tab3, tab4 = st.tabs(["Data", "Evaluasi Model", "Prediksi 2026", "Simulasi Prediksi"])

with tab1:
    st.subheader("Total kunjungan per bulan")
    total = bersih.groupby("Periode")["Jumlah"].sum()
    st.line_chart(total)
    c1, c2 = st.columns(2)
    c1.subheader("Top 10 kebangsaan")
    c1.bar_chart(bersih.groupby("Kebangsaan")["Jumlah"].sum().nlargest(10))
    c2.subheader("Per kawasan")
    c2.bar_chart(bersih.groupby("Kawasan")["Jumlah"].sum())
    with st.expander("Lihat data bersih"):
        st.dataframe(bersih)

with tab2:
    st.subheader("Perbandingan model pada data uji (2025)")
    st.dataframe(metrik.style.format("{:.2f}"))
    st.subheader("Aktual vs prediksi XGBoost (total bulanan 2025)")
    st.line_chart(uji.groupby("Periode")[["Jumlah", "Prediksi_XGBoost"]].sum())
    st.subheader("Feature importance")
    st.bar_chart(imp)

with tab3:
    st.subheader("Prediksi 12 bulan ke depan")
    pilihan = ["Semua (total)"] + sorted(fc["Kebangsaan"].unique())
    pil = st.selectbox("Kebangsaan", pilihan)
    d = fc.groupby("Periode")["Prediksi"].sum() if pil.startswith("Semua") else \
        fc[fc.Kebangsaan == pil].set_index("Periode")["Prediksi"]
    st.line_chart(d)
    st.dataframe(d.round(0).rename("Prediksi"))
    st.caption("Prediksi rekursif: ketidakpastian membesar pada bulan-bulan akhir.")

with tab4:
    st.subheader("Simulasi prediksi satu bulan")
    c1, c2 = st.columns(2)
    neg = c1.selectbox("Kebangsaan", sorted(info["Kebangsaan"].keys()), key="neg")
    bln = c2.slider("Bulan yang diprediksi", 1, 12, 1)
    l1 = c1.number_input("Kunjungan 1 bulan lalu", 0, 100000, 1000)
    l2 = c1.number_input("Kunjungan 2 bulan lalu", 0, 100000, 1000)
    l3 = c2.number_input("Kunjungan 3 bulan lalu", 0, 100000, 1000)
    l12 = c2.number_input("Kunjungan 12 bulan lalu", 0, 100000, 1000)
    if st.button("Prediksi"):
        a, b, c, d12 = (np.log1p(x) for x in (l1, l2, l3, l12))
        roll = np.log1p(np.mean([l1, l2, l3]))
        x = pd.DataFrame([{
            "Bulan_num": bln, "bulan_sin": np.sin(2*np.pi*bln/12), "bulan_cos": np.cos(2*np.pi*bln/12),
            "Kebangsaan_enc": info["Kebangsaan"][neg], "Kawasan_enc": info["Kawasan"][info["kawasan_map"][neg]],
            "lag_1": a, "lag_2": b, "lag_3": c, "lag_12": d12, "roll_mean_3": roll,
            "selisih_1_2": a - b, "selisih_1_12": a - d12}])[info["fitur"]]
        delta = model.predict(scaler.transform(x))[0]
        hasil = max(float(np.expm1(delta + roll)), 0)
        st.metric("Prediksi kunjungan", f"{hasil:,.0f} orang")
