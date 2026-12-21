import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Prediksi Wisman Kalbar", page_icon="🌏", layout="wide")

# ---------- STYLE ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1300px; }

.hero {
    background: linear-gradient(135deg, #0f766e 0%, #0ea5a4 55%, #38bdf8 100%);
    padding: 28px 34px; border-radius: 20px; color: white; margin-bottom: 22px;
    box-shadow: 0 10px 30px rgba(14,165,164,.25);
}
.hero h1 { margin: 0; font-size: 1.9rem; font-weight: 800; line-height: 1.25; color: white; }
.hero p  { margin: 6px 0 0; opacity: .9; font-size: .92rem; }
.badge {
    display: inline-block; background: rgba(255,255,255,.2); padding: 3px 12px;
    border-radius: 999px; font-size: .75rem; margin: 10px 6px 0 0; font-weight: 500;
}

.kpi {
    background: white; border-radius: 16px; padding: 18px 20px;
    border: 1px solid #e5e7eb; box-shadow: 0 2px 10px rgba(0,0,0,.04);
    border-left: 5px solid var(--c);
}
.kpi .lbl { color: #6b7280; font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
.kpi .val { color: #111827; font-size: 1.7rem; font-weight: 800; margin-top: 4px; }
.kpi .sub { color: #6b7280; font-size: .8rem; margin-top: 2px; }

.section { font-size: 1.15rem; font-weight: 700; color: #111827; margin: 26px 0 10px; }

button[data-baseweb="tab"] { font-weight: 600; font-size: .95rem; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid #e5e7eb; }
</style>
""", unsafe_allow_html=True)

PALETTE = ["#0f766e", "#0ea5a4", "#38bdf8", "#6366f1", "#f59e0b", "#ef4444", "#84cc16"]


def kpi(col, label, value, sub, color):
    col.markdown(
        f"""<div class="kpi" style="--c:{color}">
        <div class="lbl">{label}</div><div class="val">{value}</div>
        <div class="sub">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


# ---------- DATA ----------
# Ganti bagian ini dengan DataFrame prediksi Anda
# kolom wajib: Periode, Kebangsaan, Prediksi, Kawasan
@st.cache_data
def load_demo():
    rng = np.random.default_rng(1)
    negara = {
        "Malaysia": "Asia (ASEAN)", "Singapura": "Asia (ASEAN)",
        "Amerika Serikat": "Amerika", "Amerika Lainnya": "Amerika",
        "Afrika Lainnya": "Afrika", "Afrika Selatan": "Afrika",
        "Aruba": "Eropa", "Asia Lainnya": "Asia (Selain Asean)",
        "Tiongkok": "Asia (Selain Asean)", "Belanda": "Eropa",
    }
    rows = []
    for p in pd.date_range("2026-01-01", periods=12, freq="MS"):
        for n, k in negara.items():
            rows.append((p, n, round(float(rng.gamma(2, 3)), 4), k))
    return pd.DataFrame(rows, columns=["Periode", "Kebangsaan", "Prediksi", "Kawasan"])


df = load_demo()  # <- ganti dengan df_prediksi Anda
df["Periode"] = pd.to_datetime(df["Periode"])
df["Bulan"] = df["Periode"].dt.strftime("%b %Y")

# ---------- HEADER ----------
st.markdown("""
<div class="hero">
  <h1>🌏 Dashboard Prediksi Kunjungan Wisatawan Mancanegara</h1>
  <p>Provinsi Kalimantan Barat</p>
  <span class="badge">🤖 XGBoost Regressor</span>
  <span class="badge">📅 Data 2020–2025</span>
  <span class="badge">🔮 Prediksi 2026</span>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Historis", "🎯 Evaluasi Model", "🔮 Prediksi 2026", "⭐ Feature Importance"])

with tab3:
    # ---------- FILTER ----------
    f1, f2, f3 = st.columns([2, 2, 2])
    kawasan = f1.multiselect("Kawasan", sorted(df["Kawasan"].unique()), placeholder="Semua kawasan")
    cari = f2.text_input("Cari kebangsaan", placeholder="mis. Malaysia")
    bulan = f3.selectbox("Periode", ["Semua bulan"] + list(df["Bulan"].unique()))

    d = df.copy()
    if kawasan:
        d = d[d["Kawasan"].isin(kawasan)]
    if cari:
        d = d[d["Kebangsaan"].str.contains(cari, case=False)]
    if bulan != "Semua bulan":
        d = d[d["Bulan"] == bulan]

    if d.empty:
        st.warning("Tidak ada data yang cocok dengan filter.")
        st.stop()

    # ---------- KPI ----------
    per_negara = d.groupby("Kebangsaan")["Prediksi"].sum().sort_values(ascending=False)
    per_kawasan = d.groupby("Kawasan")["Prediksi"].sum().sort_values(ascending=False)
    per_bulan = d.groupby("Periode")["Prediksi"].sum()

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Total Prediksi", f"{d['Prediksi'].sum():,.0f}", "wisatawan", PALETTE[0])
    kpi(c2, "Negara Teratas", per_negara.index[0], f"{per_negara.iloc[0]:,.1f} kunjungan", PALETTE[2])
    kpi(c3, "Kawasan Teratas", per_kawasan.index[0], f"{per_kawasan.iloc[0]:,.1f} kunjungan", PALETTE[3])
    kpi(c4, "Bulan Puncak", per_bulan.idxmax().strftime("%b %Y"), f"{per_bulan.max():,.1f} kunjungan", PALETTE[4])

    # ---------- CHARTS ----------
    st.markdown('<div class="section">Ringkasan Visual</div>', unsafe_allow_html=True)
    g1, g2 = st.columns([3, 2])

    top = per_negara.head(10).reset_index().sort_values("Prediksi")
    fig_bar = px.bar(top, x="Prediksi", y="Kebangsaan", orientation="h",
                     color="Prediksi", color_continuous_scale=["#99f6e4", "#0f766e"],
                     title="Top 10 Negara Asal")
    fig_bar.update_layout(coloraxis_showscale=False, height=380, margin=dict(l=0, r=10, t=50, b=0),
                          plot_bgcolor="rgba(0,0,0,0)", yaxis_title=None, xaxis_title=None)
    g1.plotly_chart(fig_bar, use_container_width=True)

    fig_pie = px.pie(per_kawasan.reset_index(), names="Kawasan", values="Prediksi", hole=.55,
                     color_discrete_sequence=PALETTE, title="Proporsi per Kawasan")
    fig_pie.update_layout(height=380, margin=dict(l=0, r=0, t=50, b=0), legend=dict(orientation="h", y=-0.1))
    g2.plotly_chart(fig_pie, use_container_width=True)

    if d["Periode"].nunique() > 1:
        trend = d.groupby(["Periode", "Kawasan"])["Prediksi"].sum().reset_index()
        fig_line = px.area(trend, x="Periode", y="Prediksi", color="Kawasan",
                           color_discrete_sequence=PALETTE, title="Tren Prediksi Bulanan per Kawasan")
        fig_line.update_layout(height=340, margin=dict(l=0, r=0, t=50, b=0),
                               plot_bgcolor="rgba(0,0,0,0)", xaxis_title=None, yaxis_title=None,
                               legend=dict(orientation="h", y=-0.2, title=None))
        st.plotly_chart(fig_line, use_container_width=True)

    # ---------- TABLE ----------
    st.markdown('<div class="section">Detail Prediksi</div>', unsafe_allow_html=True)
    tbl = d[["Periode", "Kebangsaan", "Kawasan", "Prediksi"]].sort_values(["Periode", "Prediksi"], ascending=[True, False])
    st.dataframe(
        tbl, hide_index=True, use_container_width=True, height=420,
        column_config={
            "Periode": st.column_config.DateColumn("📅 Periode", format="MMM YYYY"),
            "Kebangsaan": st.column_config.TextColumn("🌍 Kebangsaan"),
            "Kawasan": st.column_config.TextColumn("📍 Kawasan"),
            "Prediksi": st.column_config.ProgressColumn(
                "📈 Prediksi", format="%.2f", min_value=0, max_value=float(df["Prediksi"].max())),
        },
    )
    st.download_button("⬇️ Unduh CSV", tbl.to_csv(index=False).encode(), "prediksi_2026.csv", "text/csv")
