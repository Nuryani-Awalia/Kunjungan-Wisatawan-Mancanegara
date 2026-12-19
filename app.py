# =====================================
# MEMANGGIL DATA
# =====================================

bersih, uji, fc, imp, metrik = muat()
model, scaler, info = muat_model()

# =====================================
# TAMPILAN DASHBOARD
# =====================================

tab1, tab2, tab3, tab4 = st.tabs([
    "Data Historis",
    "Evaluasi Model",
    "Prediksi 2026",
    "Feature Importance"
])

with tab1:
    st.subheader("Data Historis")
    st.dataframe(bersih, use_container_width=True)

with tab2:
    st.subheader("Metrik Evaluasi Model")
    st.dataframe(metrik, use_container_width=True)

    st.subheader("Aktual vs Prediksi (Data Uji)")
    st.dataframe(uji, use_container_width=True)

with tab3:
    st.subheader("Prediksi Tahun 2026")
    st.dataframe(fc, use_container_width=True)

    kolom_angka = fc.select_dtypes(include="number").columns.tolist()
    if kolom_angka:
        st.line_chart(fc.set_index("Periode")[kolom_angka])

with tab4:
    st.subheader("Feature Importance")
    st.dataframe(imp, use_container_width=True)
    st.bar_chart(imp.select_dtypes(include="number").iloc[:, 0])
