from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Prediksi Wisman Kalbar", page_icon="🌏", layout="wide")

# =====================================================================
# STYLE
# =====================================================================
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
.kpi .val { color: #111827; font-size: 1.6rem; font-weight: 800; margin-top: 4px; }
.kpi .sub { color: #6b7280; font-size: .8rem; margin-top: 2px; }
.section { font-size: 1.15rem; font-weight: 700; color: #111827; margin: 26px 0 10px; }
button[data-baseweb="tab"] { font-weight: 600; font-size: .95rem; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid #e5e7eb; }
</style>
""", unsafe_allow_html=True)

PALETTE = ["#0f766e", "#0ea5a4", "#38bdf8", "#6366f1", "#f59e0b", "#ef4444", "#84cc16"]
MODEL_COLORS = ["#adb5bd", "#adb5bd", "#adb5bd", "#e63946"]
BULAN_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def kpi(col, label, value, sub, color):
    col.markdown(
        f"""<div class="kpi" style="--c:{color}">
        <div class="lbl">{label}</div><div class="val">{value}</div>
        <div class="sub">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


def style_fig(fig, h=380):
    fig.update_layout(height=h, plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=40, b=0),
                      xaxis_title=None, yaxis_title=None,
                      legend=dict(orientation="h", y=-0.2, title=None))
    return fig


def fmt(n):
    return f"{n:,.0f}".replace(",", ".")


# =====================================================================
# LOAD DATA  (file hasil notebook: folder output/)
# =====================================================================
BASE = Path(__file__).parent
FOLDERS = [BASE / "output", BASE]


def find(name):
    for f in FOLDERS:
        if (f / name).exists():
            return f / name
    st.error(f"File **{name}** tidak ditemukan. Upload folder `output/` hasil notebook ke repo GitHub "
             "(sejajar dengan app.py).")
    st.stop()


@st.cache_data
def load_all():
    hist = pd.read_csv(find("data_bersih.csv"), parse_dates=["Periode"])
    pred = pd.read_csv(find("prediksi_2026.csv"), parse_dates=["Periode"])
    uji = pd.read_csv(find("prediksi_data_uji.csv"), parse_dates=["Periode"])
    evalm = pd.read_csv(find("hasil_evaluasi.csv"))
    fi = pd.read_csv(find("feature_importance.csv"))
    fi.columns = ["Fitur", "Gain"]
    return hist, pred, uji, evalm, fi


hist, pred, uji, evalm, fi = load_all()
pintu_cols = [c for c in hist.columns if "(Kab." in c]
pred["Bulan"] = pred["Periode"].dt.strftime("%b %Y")
tahun_min, tahun_max = int(hist["Tahun"].min()), int(hist["Tahun"].max())

# =====================================================================
# HEADER
# =====================================================================
st.markdown(f"""
<div class="hero">
  <h1>🌏 Dashboard Prediksi Kunjungan Wisatawan Mancanegara</h1>
  <p>Provinsi Kalimantan Barat</p>
  <span class="badge">🤖 XGBoost Regressor</span>
  <span class="badge">📅 Data {tahun_min}–{tahun_max}</span>
  <span class="badge">🔮 Prediksi {pred['Periode'].dt.year.max()}</span>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Data Historis", "🎯 Evaluasi Model", "🔮 Prediksi 2026", "⭐ Feature Importance"]
)

# =====================================================================
# TAB 1 - DATA HISTORIS
# =====================================================================
with tab1:
    f1, f2 = st.columns(2)
    thn = f1.slider("Rentang tahun", tahun_min, tahun_max, (tahun_min, tahun_max))
    kaw_pil = f2.multiselect("Kawasan", sorted(hist["Kawasan"].unique()), placeholder="Semua kawasan")

    h = hist[hist["Tahun"].between(*thn)]
    if kaw_pil:
        h = h[h["Kawasan"].isin(kaw_pil)]

    if h.empty:
        st.warning("Tidak ada data untuk filter ini.")
    else:
        tot_bln = h.groupby("Periode")["Jumlah"].sum()
        top_neg = h.groupby("Kebangsaan")["Jumlah"].sum().sort_values(ascending=False)
        pintu_tot = h[pintu_cols].sum().sort_values(ascending=False)

        c1, c2, c3, c4 = st.columns(4)
        kpi(c1, "Total Kunjungan", fmt(h["Jumlah"].sum()), f"{thn[0]}–{thn[1]}", PALETTE[0])
        kpi(c2, "Rata-rata / Bulan", fmt(tot_bln.mean()), "wisatawan", PALETTE[2])
        kpi(c3, "Negara Teratas", top_neg.index[0], f"{fmt(top_neg.iloc[0])} kunjungan", PALETTE[3])
        kpi(c4, "Pintu Teratas", pintu_tot.index[0].split(" (")[0], f"{fmt(pintu_tot.iloc[0])} kunjungan", PALETTE[4])

        st.markdown('<div class="section">Tren Total Kunjungan Bulanan</div>', unsafe_allow_html=True)
        fig = px.area(tot_bln.reset_index(), x="Periode", y="Jumlah", color_discrete_sequence=[PALETTE[1]])
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)

        g1, g2 = st.columns(2)
        top10 = top_neg.head(10).reset_index().sort_values("Jumlah")
        fig = px.bar(top10, x="Jumlah", y="Kebangsaan", orientation="h", color="Jumlah",
                     color_continuous_scale=["#99f6e4", "#0f766e"], title="10 Kebangsaan Terbanyak")
        fig.update_layout(coloraxis_showscale=False)
        g1.plotly_chart(style_fig(fig), use_container_width=True)

        pt = pintu_tot.reset_index()
        pt.columns = ["Pintu", "Jumlah"]
        pt["Pintu"] = pt["Pintu"].str.split(" \\(").str[0]
        fig = px.bar(pt.sort_values("Jumlah"), x="Jumlah", y="Pintu", orientation="h", color="Jumlah",
                     color_continuous_scale=["#fed7aa", "#e76f51"], title="Kunjungan per Pintu Masuk")
        fig.update_layout(coloraxis_showscale=False)
        g2.plotly_chart(style_fig(fig), use_container_width=True)

        g3, g4 = st.columns([2, 3])
        kaw = h.groupby("Kawasan")["Jumlah"].sum().reset_index()
        fig = px.pie(kaw, names="Kawasan", values="Jumlah", hole=.55, color_discrete_sequence=PALETTE,
                     title="Proporsi per Kawasan")
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.1))
        g3.plotly_chart(fig, use_container_width=True)

        musim = h.groupby(h["Periode"].dt.month)["Jumlah"].sum() / h["Tahun"].nunique()
        musim = musim.reindex(range(1, 13)).fillna(0)
        fig = px.bar(x=BULAN_ID, y=musim.values, color_discrete_sequence=["#457b9d"],
                     title="Pola Musiman: Rata-rata Total per Bulan")
        g4.plotly_chart(style_fig(fig), use_container_width=True)

        st.markdown('<div class="section">Data Bersih</div>', unsafe_allow_html=True)
        tampil = h[["Periode", "Kebangsaan", "Kawasan"] + pintu_cols + ["Jumlah"]].sort_values(
            ["Periode", "Jumlah"], ascending=[False, False])
        tampil = tampil.rename(columns={c: c.split(" (")[0] for c in pintu_cols})
        st.dataframe(tampil, hide_index=True, use_container_width=True, height=380,
                     column_config={"Periode": st.column_config.DateColumn("Periode", format="MMM YYYY")})

# =====================================================================
# TAB 2 - EVALUASI MODEL
# =====================================================================
with tab2:
    e = evalm.set_index("Model")
    xgb_row = e.loc["XGBoost (tuned)"]
    naive_row = e.loc["Naive (bulan lalu)"]
    turun = 100 * (naive_row["MAE"] - xgb_row["MAE"]) / naive_row["MAE"]

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "MAE XGBoost", f"{xgb_row['MAE']:,.1f}", f"turun {turun:.1f}% vs Naive", PALETTE[0])
    kpi(c2, "RMSE XGBoost", f"{xgb_row['RMSE']:,.1f}", "data uji 2025", PALETTE[2])
    kpi(c3, "R²", f"{xgb_row['R2']:.3f}", "kecocokan model", PALETTE[3])
    kpi(c4, "WAPE", f"{xgb_row['WAPE (%)']:.1f}%", f"MAPE total bulanan {xgb_row['MAPE total bulanan (%)']:.1f}%", PALETTE[4])

    st.markdown('<div class="section">Perbandingan Model (Data Uji 2025)</div>', unsafe_allow_html=True)
    st.dataframe(e.style.format("{:,.3f}").highlight_min(subset=["MAE", "RMSE", "WAPE (%)"], color="#ccfbf1")
                 .highlight_max(subset=["R2"], color="#ccfbf1"), use_container_width=True)

    cols = st.columns(3)
    for col, m in zip(cols, ["MAE", "RMSE", "WAPE (%)"]):
        fig = px.bar(e.reset_index(), x="Model", y=m, color="Model",
                     color_discrete_sequence=MODEL_COLORS, title=m)
        fig.update_layout(showlegend=False)
        col.plotly_chart(style_fig(fig, 320), use_container_width=True)

    st.markdown('<div class="section">Aktual vs Prediksi</div>', unsafe_allow_html=True)
    pilih = st.selectbox("Tampilkan untuk", ["Total semua kebangsaan"] + sorted(uji["Kebangsaan"].unique()))
    u = uji if pilih.startswith("Total") else uji[uji["Kebangsaan"] == pilih]
    s = u.groupby("Periode")[["Jumlah", "Prediksi_XGBoost"]].sum().reset_index()
    fig = go.Figure()
    fig.add_scatter(x=s["Periode"], y=s["Jumlah"], mode="lines+markers", name="Aktual", line=dict(color="#1d3557"))
    fig.add_scatter(x=s["Periode"], y=s["Prediksi_XGBoost"], mode="lines+markers", name="Prediksi XGBoost",
                    line=dict(color="#e63946", dash="dash"))
    st.plotly_chart(style_fig(fig, 360), use_container_width=True)

    g1, g2 = st.columns(2)
    mx = float(max(uji["Jumlah"].max(), uji["Prediksi_XGBoost"].max()) * 1.05)
    fig = px.scatter(uji, x="Jumlah", y="Prediksi_XGBoost", hover_data=["Kebangsaan", "Periode"],
                     opacity=.55, color_discrete_sequence=["#457b9d"], title="Aktual vs Prediksi (semua baris uji)")
    fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(color="#ef4444", dash="dash"))
    g1.plotly_chart(style_fig(fig, 380), use_container_width=True)

    resid = uji["Jumlah"] - uji["Prediksi_XGBoost"]
    fig = px.histogram(resid, nbins=40, color_discrete_sequence=["#2a9d8f"], title="Distribusi Residual")
    fig.update_layout(showlegend=False)
    g2.plotly_chart(style_fig(fig, 380), use_container_width=True)

    kontrib = (resid.abs().groupby(uji["Kebangsaan"]).sum() / resid.abs().sum() * 100).sort_values(ascending=False).head(5)
    st.info("**Kontribusi terbesar terhadap total kesalahan:** " +
            ", ".join(f"{k} ({v:.1f}%)" for k, v in kontrib.items()))

# =====================================================================
# TAB 3 - PREDIKSI 2026
# =====================================================================
with tab3:
    f1, f2, f3 = st.columns(3)
    kawasan = f1.multiselect("Kawasan ", sorted(pred["Kawasan"].dropna().unique()), placeholder="Semua kawasan")
    cari = f2.text_input("Cari kebangsaan", placeholder="mis. Malaysia")
    bulan = f3.selectbox("Periode", ["Semua bulan"] + list(pred["Bulan"].unique()))

    d = pred.copy()
    if kawasan:
        d = d[d["Kawasan"].isin(kawasan)]
    if cari:
        d = d[d["Kebangsaan"].str.contains(cari, case=False)]
    if bulan != "Semua bulan":
        d = d[d["Bulan"] == bulan]

    if d.empty:
        st.warning("Tidak ada data yang cocok dengan filter.")
    else:
        per_negara = d.groupby("Kebangsaan")["Prediksi"].sum().sort_values(ascending=False)
        per_kawasan = d.groupby("Kawasan")["Prediksi"].sum().sort_values(ascending=False)
        per_bulan = d.groupby("Periode")["Prediksi"].sum()

        total_2026 = pred["Prediksi"].sum()
        total_2025 = hist.loc[hist["Tahun"] == tahun_max, "Jumlah"].sum()
        growth = 100 * (total_2026 - total_2025) / total_2025

        c1, c2, c3, c4 = st.columns(4)
        kpi(c1, "Total Prediksi", fmt(d["Prediksi"].sum()), "wisatawan (sesuai filter)", PALETTE[0])
        kpi(c2, "Negara Teratas", per_negara.index[0], f"{fmt(per_negara.iloc[0])} kunjungan", PALETTE[2])
        kpi(c3, "Bulan Puncak", per_bulan.idxmax().strftime("%b %Y"), f"{fmt(per_bulan.max())} kunjungan", PALETTE[3])
        kpi(c4, f"vs Aktual {tahun_max}", f"{growth:+.1f}%", f"{fmt(total_2026)} vs {fmt(total_2025)}", PALETTE[4])

        st.markdown('<div class="section">Ringkasan Visual</div>', unsafe_allow_html=True)
        g1, g2 = st.columns([3, 2])
        top = per_negara.head(10).reset_index().sort_values("Prediksi")
        fig = px.bar(top, x="Prediksi", y="Kebangsaan", orientation="h", color="Prediksi",
                     color_continuous_scale=["#99f6e4", "#0f766e"], title="Top 10 Negara Asal")
        fig.update_layout(coloraxis_showscale=False)
        g1.plotly_chart(style_fig(fig), use_container_width=True)

        fig = px.pie(per_kawasan.reset_index(), names="Kawasan", values="Prediksi", hole=.55,
                     color_discrete_sequence=PALETTE, title="Proporsi per Kawasan")
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.1))
        g2.plotly_chart(fig, use_container_width=True)

        tot_hist = hist.groupby("Periode")["Jumlah"].sum()
        tot_pred = pred.groupby("Periode")["Prediksi"].sum()
        fig = go.Figure()
        fig.add_scatter(x=tot_hist.index, y=tot_hist.values, name="Data historis", line=dict(color="#1d3557"))
        fig.add_scatter(x=tot_pred.index, y=tot_pred.values, name="Prediksi", mode="lines+markers",
                        line=dict(color="#e63946", dash="dash"))
        fig.update_layout(title="Historis vs Prediksi Total Bulanan")
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)

        st.markdown('<div class="section">Detail Prediksi</div>', unsafe_allow_html=True)
        tbl = d[["Periode", "Kebangsaan", "Kawasan", "Prediksi"]].sort_values(
            ["Periode", "Prediksi"], ascending=[True, False])
        st.dataframe(
            tbl, hide_index=True, use_container_width=True, height=420,
            column_config={
                "Periode": st.column_config.DateColumn("📅 Periode", format="MMM YYYY"),
                "Kebangsaan": st.column_config.TextColumn("🌍 Kebangsaan"),
                "Kawasan": st.column_config.TextColumn("📍 Kawasan"),
                "Prediksi": st.column_config.ProgressColumn(
                    "📈 Prediksi", format="%.0f", min_value=0, max_value=float(pred["Prediksi"].max())),
            },
        )
        st.download_button("⬇️ Unduh CSV", tbl.to_csv(index=False).encode(), "prediksi_2026.csv", "text/csv")

# =====================================================================
# TAB 4 - FEATURE IMPORTANCE
# =====================================================================
with tab4:
    imp = fi.sort_values("Gain")
    fig = px.bar(imp, x="Gain", y="Fitur", orientation="h", color="Gain",
                 color_continuous_scale=["#fde68a", "#f59e0b"], title="Feature Importance XGBoost (gain)")
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_fig(fig, 480), use_container_width=True)
    teratas = fi.sort_values("Gain", ascending=False).iloc[0]
    st.info(f"Fitur paling berpengaruh: **{teratas['Fitur']}**.")
