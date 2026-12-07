"""Dashboard Skripsi — Jakarta House Price Prediction.

Jalankan dari root project:
    streamlit run dashboard/app.py

Membaca model dan tabel dari eksperimen yang benar-benar dijalankan.
Tidak memilih ulang model menggunakan metrik holdout.
"""

from pathlib import Path
import html
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ======================= 1. KONFIGURASI =======================
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
TABLE_DIR = ROOT / "results" / "tables"
MODEL_FILE = MODEL_DIR / "model_terpilih.joblib"
META_FILE = MODEL_DIR / "metadata_model.json"

JUDUL = (
    "Perbandingan Algoritma Regresi Linear Berganda, Random Forest, "
    "dan XGBoost untuk Prediksi Harga Rumah di DKI Jakarta"
)
PENULIS = "Ilsan Hidayatuloh"
NPM = "41155050230013"  # Sesuai NPM pada halaman judul BAB I–III
PHOTO_URL = (
    "https://images.unsplash.com/photo-1740500892840-c6f243e2c71e"
    "?auto=format&fit=crop&w=1800&q=85"
)
WARNA = {
    "Regresi Linear Berganda": "#64748b",
    "Random Forest": "#0c8c87",
    "XGBoost": "#2563eb",
}
PREDIKTOR = [
    "district", "city", "bed_rooms", "bath_rooms", "carport",
    "land_area", "building_area",
]

st.set_page_config(
    page_title="Skripsi | Prediksi Harga Rumah Jakarta",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ======================= 2. TAMPILAN & ANIMASI =======================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root { --navy:#0c2340; --teal:#0a9b98; --blue:#2563eb; --muted:#607086; }
html, body, [class*="css"], [data-testid="stApp"] {
    font-family:'DM Sans',sans-serif;
}
[data-testid="stAppViewContainer"] {
    background:linear-gradient(180deg,#eef4fa 0%,#ffffff 32%,#f6f9fc 100%);
}
.block-container { max-width:1280px; padding-top:1.5rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Plus Jakarta Sans',sans-serif; letter-spacing:-.035em; }
[data-testid="stSidebar"] { background:#0c2340; }
[data-testid="stSidebar"] * { color:#eaf4ff !important; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color:#0c2340 !important; }
[data-testid="stSidebar"] div[role="radiogroup"] label { border-radius:12px; }
.hero {
  padding:2.2rem 2.4rem; border-radius:24px; min-height:280px;
  color:#fff; position:relative; overflow:hidden;
  background:linear-gradient(95deg,rgba(8,28,52,.98) 0%,rgba(8,40,68,.94) 47%,rgba(7,61,87,.25) 100%),
             url('https://images.unsplash.com/photo-1740500892840-c6f243e2c71e?auto=format&fit=crop&w=1800&q=85') center 44%/cover;
  box-shadow:0 20px 48px rgba(11,35,65,.16);
}
.hero:after {
  content:''; position:absolute; width:230px;height:230px; right:10%;top:-145px;
  background:rgba(25,215,202,.17);filter:blur(4px);border-radius:50%;
  animation:floatBubble 7s ease-in-out infinite;
}
.eyebrow { text-transform:uppercase; letter-spacing:.16em; font-size:.72rem;
 font-weight:800; color:#87ece7; margin-bottom:1rem; }
.hero h1 { color:white!important; font-size:clamp(1.6rem,3.4vw,2.8rem);
    line-height:1.2; font-weight:800; max-width:810px; margin:0 0 .9rem 0; }
.hero p { color:#d9e8f7; font-size:1rem; max-width:730px; line-height:1.6; }
.tag-row { display:flex;gap:.5rem;flex-wrap:wrap;margin-top:1.3rem; }
.tag { font-size:.75rem;border:1px solid #ffffff55; border-radius:50px;
 padding:.35rem .8rem; background:#ffffff18;color:#fff; }
.floating-card {
 background:#fff;border:1px solid #e1eaf3;border-radius:18px;
 padding:1.2rem 1.3rem; box-shadow:0 12px 32px rgba(22,53,89,.065);
 animation:riseIn .7s ease both; margin-bottom:.6rem;
}
.floating-card:hover {transform:translateY(-3px);box-shadow:0 18px 38px rgba(22,53,89,.1);transition:.2s;}
.metric-label { color:#63738a;letter-spacing:.07em;text-transform:uppercase;font-size:.7rem;font-weight:800; }
.metric-value { color:#0c2340;font-weight:800;font-size:1.55rem;margin-top:.4rem; }
.metric-note { color:#6d8093;font-size:.75rem;margin-top:.2rem; }
.section-label { font-size:.8rem;color:#089c98;font-weight:800;text-transform:uppercase;letter-spacing:.1em;margin-top:1.3rem; }
.insight {padding:1rem 1.2rem;border-radius:14px;background:#eaf8f7;color:#154c55;
 border-left:4px solid #0eaaa2;margin:1rem 0; line-height:1.65;}
.warning-box {padding:1rem 1.2rem;border-radius:14px;background:#fff8ec;color:#6d4d16;
 border-left:4px solid #d5a32f;margin:1rem 0;line-height:1.65;}
.result-box {background:linear-gradient(135deg,#0c2340,#106f79);
 padding:2rem;border-radius:20px;color:white;box-shadow:0 15px 35px #0c23402a;
 animation:riseIn .6s ease both;}
.result-box .amount {font-size:clamp(1.6rem,3.2vw,2.6rem);font-weight:800; margin:.4rem 0;}
.result-box small {color:#cbe9ec;}
.step {background:white;border:1px solid #dfebf1;padding:1.1rem;border-radius:15px;
 margin:.55rem 0;box-shadow:0 8px 22px #1c40610b;}
.step b {color:#0a7e84;}
.footer {text-align:center;color:#75879a;font-size:.78rem;margin-top:2.5rem;padding:1.2rem;border-top:1px solid #e2ebf2;}
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button {
 border-radius:12px!important;background:linear-gradient(90deg,#0b8b91,#1376a1)!important;
 border:none!important;font-weight:700!important;min-height:2.8rem;
}
@keyframes riseIn {from {opacity:0;transform:translateY(14px)}to {opacity:1;transform:translateY(0)}}
@keyframes floatBubble {0%,100%{transform:translateY(0)}50%{transform:translateY(18px)}}
@media(max-width:740px){.hero{padding:1.5rem;min-height:245px}.block-container{padding-left:1rem;padding-right:1rem}}
@media(prefers-reduced-motion:reduce){.floating-card,.result-box,.hero:after{animation:none!important}}
</style>
""",
    unsafe_allow_html=True,
)


def rupiah(angka, pendek=False):
    """Format nominal berlabel, tanpa mengubah satuan data model."""
    if angka is None or not np.isfinite(float(angka)):
        return "—"
    angka = float(angka)
    if pendek:
        if abs(angka) >= 1e12:
            return f"Rp {angka/1e12:,.2f} triliun".replace(",", "_").replace(".", ",").replace("_", ".")
        if abs(angka) >= 1e9:
            return f"Rp {angka/1e9:,.2f} miliar".replace(",", "_").replace(".", ",").replace("_", ".")
        if abs(angka) >= 1e6:
            return f"Rp {angka/1e6:,.2f} juta".replace(",", "_").replace(".", ",").replace("_", ".")
    return "Rp " + f"{angka:,.0f}".replace(",", ".")


def metric_card(label, value, note=""):
    st.markdown(
        '<div class="floating-card">'
        f'<div class="metric-label">{html.escape(str(label))}</div>'
        f'<div class="metric-value">{html.escape(str(value))}</div>'
        f'<div class="metric-note">{html.escape(str(note))}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat model prediksi...")
def baca_model(path, modified):
    # File joblib hanya boleh berasal dari proses penelitian milik sendiri.
    return joblib.load(path)


def baca_tabel(nama):
    file = TABLE_DIR / nama
    if file.is_file():
        return pd.read_csv(file)
    return pd.DataFrame()


# ======================= 3. DATA HASIL PENELITIAN =======================
model_ada = MODEL_FILE.is_file()
meta_ada = META_FILE.is_file()
meta = {}
if meta_ada:
    try:
        meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        st.error(f"Metadata model tidak dapat dibaca: {exc}")

cv = baca_tabel("cv_ringkasan.csv")
holdout = baca_tabel("metrik_holdout.csv")
fold = baca_tabel("cv_lipatan.csv")
kelompok = baca_tabel("metrik_kelompok_harga.csv")
prediksi = baca_tabel("prediksi_dan_residual_holdout.csv")
pemenang = str(meta.get("model_terpilih", "Belum tersedia"))


# ======================= 4. NAVIGASI =======================
with st.sidebar:
    st.markdown("### 🏙️ JAKARTA HOUSE PRICE")
    st.caption("SKRIPSI · TEKNIK INFORMATIKA")
    st.divider()
    halaman = st.radio(
        "Menu dashboard",
        ["🏠 Beranda & Prediksi", "📊 Perbandingan Model",
            "📖 Metodologi & Storytelling"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Model terpilih dari CV**")
    st.write(pemenang)
    st.caption("Dasar pemilihan: rata-rata RMSE 5-fold CV pada data latih.")
    st.divider()
    st.write(f"**{PENULIS}**")
    st.caption(f"NPM {NPM} · Universitas Langlangbuana")

st.markdown(
    '<div class="hero">'
    '<div class="eyebrow">Skripsi · Machine Learning · DKI Jakarta</div>'
    f'<h1>{html.escape(JUDUL)}</h1>'
    '<p>Eksperimen komparatif tiga algoritma untuk mengestimasi '
    'harga <b>penawaran</b> rumah berdasarkan tujuh karakteristik properti.</p>'
    '<div class="tag-row"><span class="tag">Regresi Linear Berganda</span>'
    '<span class="tag">Random Forest</span><span class="tag">XGBoost</span>'
    '<span class="tag">CRISP-DM</span></div></div>',
    unsafe_allow_html=True,
)
st.caption(
    "Foto latar: Monas, Jakarta · Unsplash (lihat kredit pada bagian bawah dashboard)")

st.markdown('<p class="section-label">Ringkasan penelitian</p>',
            unsafe_allow_html=True)
a, b, c, d = st.columns(4)
with a:
    metric_card("Model dari CV", pemenang, "Bukan berdasarkan hasil holdout")
with b:
    metric_card("RMSE CV terpilih", rupiah(
        meta.get("rmse_cv_rupiah"), True), "Rata-rata 5 fold data latih")
with c:
    metric_card("RMSE holdout", rupiah(
        meta.get("rmse_holdout_rupiah"), True), "Evaluasi pada 20% data uji")
with d:
    metric_card("Fitur penelitian", "7 atribut",
                "Lokasi, ukuran, ruang, carport")


# ======================= 5. BERANDA / PREDIKSI =======================
if halaman == "🏠 Beranda & Prediksi":
    st.markdown("## Estimasi harga penawaran rumah")
    st.write("Masukkan karakteristik rumah. Prediksi hanya menggunakan model yang terpilih berdasarkan **RMSE CV data latih**.")

    if not (model_ada and meta_ada):
        st.warning(
            "File model/metadata belum tersedia. Jalankan notebook `notebooks/skripsi_experiment.ipynb` "
            "hingga cell Deployment, kemudian jalankan ulang aplikasi."
        )
        st.code("streamlit run dashboard/app.py", language="bash")
    else:
        kota_map = meta.get("city_district_train", {})
        if not kota_map:
            st.error(
                "Metadata belum memiliki daftar city_district_train. Jalankan ulang cell Deployment.")
        else:
            with st.form("form_prediksi", clear_on_submit=False):
                left, right = st.columns(2, gap="large")
                with left:
                    kota = st.selectbox("Kota administratif", sorted(kota_map))
                    wilayah = kota_map.get(kota, [])
                    district = st.selectbox(
                        "District / label wilayah", wilayah)
                    kamar = st.number_input(
                        "Jumlah kamar tidur", min_value=0, max_value=100, value=3, step=1)
                    mandi = st.number_input(
                        "Jumlah kamar mandi", min_value=0, max_value=100, value=2, step=1)
                with right:
                    parkir = st.number_input(
                        "Kapasitas carport", min_value=0, max_value=100, value=1, step=1)
                    tanah = st.number_input(
                        "Luas tanah (satuan pada dataset)", min_value=1.0, value=120.0, step=1.0)
                    bangunan = st.number_input(
                        "Luas bangunan (satuan pada dataset)", min_value=1.0, value=100.0, step=1.0)
                    st.caption(
                        "Input lokasi dibatasi pada kombinasi kota–district yang tersedia saat pelatihan.")
                submit = st.form_submit_button(
                    "✨ Hitung Estimasi Harga", type="primary", use_container_width=True)

            if submit:
                input_df = pd.DataFrame([{
                    "district": district, "city": kota,
                    "bed_rooms": kamar, "bath_rooms": mandi, "carport": parkir,
                    "land_area": tanah, "building_area": bangunan,
                }])[PREDIKTOR]
                try:
                    model = baca_model(
                        str(MODEL_FILE), MODEL_FILE.stat().st_mtime_ns)
                    estimasi = float(model.predict(input_df)[0])
                except Exception as exc:
                    st.error(f"Prediksi tidak dapat diproses: {exc}")
                else:
                    if not np.isfinite(estimasi) or estimasi <= 0:
                        st.warning(
                            "Model menghasilkan nilai tidak positif/tidak valid. Jangan gunakan hasil ini sebagai acuan harga.")
                    else:
                        st.markdown(
                            '<div class="result-box"><small>ESTIMASI HARGA PENAWARAN</small>'
                            f'<div class="amount">{html.escape(rupiah(estimasi))}</div>'
                            f'<small>Model: {html.escape(pemenang)} · Bukan harga transaksi akhir</small></div>',
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            "RMSE adalah ukuran galat rata-rata kuadrat berakar pada data evaluasi; "
                            "bukan batas kesalahan yang dijamin untuk setiap prediksi individual."
                        )
                        with st.expander("Lihat tujuh input yang digunakan"):
                            st.dataframe(
                                input_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="insight"><b>Cara menggunakan estimasi:</b> hasil ini hanya informasi pembanding '
                'berdasarkan pola harga listing dalam dataset. Untuk keputusan properti nyata, '
                'tetap periksa kondisi rumah, kelengkapan legal, lokasi, dan harga transaksi pembanding.</div>',
                unsafe_allow_html=True)


# ======================= 6. PERBANDINGAN MODEL =======================
elif halaman == "📊 Perbandingan Model":
    st.markdown("## Perbandingan tiga algoritma")
    st.write("**Pemenang penelitian ditetapkan dari RMSE rata-rata cross-validation pada data latih**, "
             "sebelum melihat hasil holdout. Metrik lain menjelaskan sisi kinerja yang berbeda.")

    if {"Algoritma", "RMSE_CV_Mean"}.issubset(cv.columns):
        st.subheader("01 · Kriteria utama — RMSE Cross-Validation")
        cv_grafik = cv.sort_values("RMSE_CV_Mean").copy()
        cv_grafik["RMSE (miliar Rp)"] = cv_grafik["RMSE_CV_Mean"] / 1e9
        fig = px.bar(
            cv_grafik, x="RMSE (miliar Rp)", y="Algoritma", orientation="h",
            color="Algoritma", color_discrete_map=WARNA,
            text="RMSE (miliar Rp)",
            hover_data={"RMSE_CV_Mean": ":,.0f"},
        )
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_layout(
            height=330, showlegend=False, margin=dict(l=10, r=60, t=15, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            yaxis={"categoryorder": "array", "categoryarray": cv_grafik["Algoritma"].tolist()[
                ::-1]},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.success(
            f"Model yang dipilih berdasarkan hasil validasi silang: **{pemenang}**.")
        kolom_cv = [c for c in ["Algoritma", "RMSE_CV_Mean",
                                "RMSE_CV_Std", "RMSE_CV_Min", "RMSE_CV_Max"] if c in cv.columns]
        st.dataframe(cv[kolom_cv], use_container_width=True, hide_index=True)
    else:
        st.info("Tabel `results/tables/cv_ringkasan.csv` belum tersedia. Jalankan cell pemilihan model di notebook.")

    if {"Algoritma", "MAE", "MSE", "RMSE", "R2"}.issubset(holdout.columns):
        st.subheader("02 · Evaluasi data uji (holdout)")
        st.caption(
            "Seluruh algoritma diuji pada data yang sama. Hasil ini untuk mengevaluasi generalisasi, bukan memilih ulang pemenang.")
        tampil = holdout.copy()
        tampil["MAE"] = tampil["MAE"].map(lambda x: rupiah(x, True))
        tampil["RMSE"] = tampil["RMSE"].map(lambda x: rupiah(x, True))
        tampil["MSE"] = tampil["MSE"].map(lambda x: f"{x:.3e} Rp²")
        tampil["R2"] = tampil["R2"].map(lambda x: f"{x:.4f}")
        st.dataframe(tampil[["Algoritma", "MAE", "MSE", "RMSE", "R2"]],
                     use_container_width=True, hide_index=True)

        pilih_metrik = st.selectbox(
            "Lihat perbandingan metrik", ["MAE", "RMSE", "R2"])
        data_chart = holdout.copy()
        skala = 1e9 if pilih_metrik in ("MAE", "RMSE") else 1
        xlabel = f"{pilih_metrik} (miliar Rp)" if skala == 1e9 else "R²"
        data_chart[xlabel] = data_chart[pilih_metrik] / skala
        fig = px.bar(data_chart, x="Algoritma", y=xlabel,
                     color="Algoritma", color_discrete_map=WARNA)
        fig.update_layout(height=355, showlegend=False, margin=dict(t=20, b=15),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        kolom_terbaik = "R2" if pilih_metrik == "R2" else pilih_metrik
        idx = holdout[kolom_terbaik].idxmax(
        ) if kolom_terbaik == "R2" else holdout[kolom_terbaik].idxmin()
        unggul = str(holdout.loc[idx, "Algoritma"])
        jika_berbeda = (
            f"Pada metrik {pilih_metrik}, **{unggul}** lebih baik, tetapi "
            f"model utama tetap **{pemenang}** karena kriteria pemilihan yang ditetapkan "
            "sebelum pengujian adalah RMSE CV. Perbedaan ini dibahas sebagai temuan, "
            "bukan alasan mengubah pemenang setelah melihat holdout."
            if unggul != pemenang else
            f"Pada metrik {pilih_metrik}, **{pemenang}** juga menunjukkan hasil terbaik pada holdout."
        )
        st.info(jika_berbeda)
        st.markdown(
            '<div class="insight"><b>Makna metrik:</b> MAE = rata-rata besar kesalahan absolut; '
            'MSE = rata-rata kuadrat kesalahan (Rp²); RMSE = kesalahan yang lebih peka '
            'terhadap selisih besar; R² = ukuran perbandingan kinerja terhadap prediksi '
            'konstan pada data evaluasi yang sama. RMSE dan MAE lebih rendah lebih baik; R² lebih tinggi lebih baik.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("Tabel `results/tables/metrik_holdout.csv` belum tersedia.")

    if not fold.empty and "Fold" in fold.columns:
        st.subheader("03 · Kestabilan skor di lima fold")
        long_fold = fold.melt(
            id_vars="Fold", var_name="Algoritma", value_name="RMSE")
        long_fold["RMSE (miliar Rp)"] = long_fold["RMSE"] / 1e9
        fig = px.line(long_fold, x="Fold", y="RMSE (miliar Rp)", color="Algoritma", markers=True,
                      color_discrete_map=WARNA)
        fig.update_layout(height=365, margin=dict(t=20, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Simpangan baku lebih rendah berarti skor pada lima fold ini lebih seragam; tidak otomatis berarti model paling akurat atau stabil untuk seluruh kondisi pasar.")

    if {"Algoritma", "Kelompok", "Jumlah", "RMSE"}.issubset(kelompok.columns):
        st.subheader("04 · Kesalahan menurut kelompok harga")
        fig = px.bar(kelompok, x="Kelompok", y="RMSE", color="Algoritma", barmode="group",
                     category_orders={"Kelompok": [
                         "Rendah", "Menengah", "Tinggi"]},
                     color_discrete_map=WARNA, hover_data=["Jumlah"])
        fig.update_layout(height=370, margin=dict(t=15, b=10),
                          yaxis_title="RMSE (Rp)", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Batas kelompok berasal dari tertil harga pada data latih, lalu diterapkan pada data uji.")

    tersedia_pred = [n for n in WARNA if f"pred_{n}" in prediksi.columns]
    if "price_aktual" in prediksi.columns and tersedia_pred:
        st.subheader("05 · Aktual, prediksi, dan residual")
        nama_plot = st.selectbox("Algoritma yang dianalisis", tersedia_pred)
        plot_df = pd.DataFrame({
            "Harga aktual (miliar Rp)": prediksi["price_aktual"] / 1e9,
            "Harga prediksi (miliar Rp)": prediksi[f"pred_{nama_plot}"] / 1e9,
        }).dropna()
        jenis_grafik = st.radio(
            "Jenis analisis", ["Aktual vs Prediksi", "Residual"], horizontal=True)
        if jenis_grafik == "Aktual vs Prediksi":
            fig = px.scatter(plot_df, x="Harga aktual (miliar Rp)", y="Harga prediksi (miliar Rp)",
                             opacity=.45, color_discrete_sequence=[WARNA.get(nama_plot, "#0c8c87")])
            low = float(min(plot_df.min()))
            high = float(max(plot_df.max()))
            fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines",
                                     name="Prediksi ideal", line=dict(dash="dash", color="#e09a43")))
        else:
            plot_df["Residual (miliar Rp)"] = plot_df["Harga aktual (miliar Rp)"] - \
                plot_df["Harga prediksi (miliar Rp)"]
            fig = px.scatter(plot_df, x="Harga prediksi (miliar Rp)", y="Residual (miliar Rp)",
                             opacity=.45, color_discrete_sequence=[WARNA.get(nama_plot, "#0c8c87")])
            fig.add_hline(y=0, line_dash="dash", line_color="#e09a43")
        fig.update_layout(height=430, margin=dict(t=25, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Residual = harga listing aktual − prediksi. Residual positif artinya model memprediksi terlalu rendah; residual negatif artinya terlalu tinggi.")


# ======================= 7. METODOLOGI & STORYTELLING =======================
else:
    st.markdown("## Alur penelitian dan cara menjelaskannya")
    st.write("Penelitian menggunakan CRISP-DM, dengan sumber data, tujuh prediktor, "
             "pembagian 80:20, dan prosedur evaluasi yang sepadan untuk ketiga algoritma.")

    langkah = [
        ("01 · Business Understanding",
         "Menetapkan tujuan: mengestimasi harga penawaran, membandingkan algoritma, dan menyiapkan dashboard."),
        ("02 · Data Understanding",
         "Memeriksa 10.000 data awal, struktur kolom, missing value, profil berulang, variasi harga, dan komposisi kota."),
        ("03 · Data Preparation", "Menentukan data layak; membagi data 80:20; imputasi median dan One-Hot Encoding dipelajari hanya dari bagian latih dalam pipeline."),
        ("04 · Modeling", "Regresi Linear Berganda menjadi baseline. Random Forest dan XGBoost menggunakan RandomizedSearchCV, 8 iterasi dan 5-fold CV."),
        ("05 · Evaluation", "Memilih algoritma dari rata-rata RMSE CV terkecil, lalu menilai ketiganya dengan MAE, MSE, RMSE, R², residual, dan kelompok harga pada holdout."),
        ("06 · Deployment", "Menyimpan pipeline terpilih menggunakan joblib dan menyediakan prediksi dari tujuh atribut di dashboard Streamlit."),
    ]
    for title, isi in langkah:
        st.markdown(
            f'<div class="step"><b>{html.escape(title)}</b><br>{html.escape(isi)}</div>', unsafe_allow_html=True)

    st.subheader("Mengapa model terbaik tidak harus menang di semua metrik?")
    st.markdown(
        '<div class="insight">Sejak sebelum eksperimen, penelitian telah menetapkan <b>rata-rata RMSE '
        '5-fold CV data latih</b> sebagai aturan pemilihan. Artinya, model utama ditentukan '
        'dari aturan tersebut, <b>bukan</b> dengan mencari metrik mana yang kebetulan '
        'membuat satu model terlihat terbaik di data uji.</div>', unsafe_allow_html=True,
    )
    st.write(
        "Contohnya, jika Random Forest menghasilkan RMSE CV terendah tetapi Regresi Linear Berganda "
        "memiliki MAE holdout terendah, Random Forest tetap dipilih. Pembahasan BAB IV menjelaskan "
        "bahwa model linear lebih baik pada rata-rata kesalahan absolut di holdout, sedangkan "
        "Random Forest unggul pada kriteria utama yang sudah ditetapkan. "
        "Keduanya merupakan informasi yang penting, tanpa mengubah aturan setelah melihat hasil."
    )
    st.markdown(
        '<div class="warning-box"><b>Catatan metodologis:</b> RMSE CV kecil tidak menjamin '
        'hasil terbaik untuk setiap rumah, kelompok harga, atau fold. '
        'Jika performa model turun pada holdout atau kelompok harga tinggi, '
        'laporkan sebagai keterbatasan generalisasi, bukan menutupinya.</div>',
        unsafe_allow_html=True,
    )
    with st.expander("Naskah singkat presentasi / sidang"):
        st.write(
            f"Penelitian ini membandingkan Regresi Linear Berganda, Random Forest, dan XGBoost "
            f"dalam memprediksi harga penawaran rumah di DKI Jakarta. Ketiga model dilatih "
            f"dengan tujuh fitur yang sama dan dinilai menggunakan validasi silang lima fold "
            f"pada data latih. Sesuai metode yang telah ditetapkan, model dipilih dari "
            f"rata-rata RMSE cross-validation paling rendah. Berdasarkan hasil eksperimen "
            f"yang tersimpan, model terpilih adalah {pemenang}. Evaluasi pada data uji "
            f"kemudian digunakan untuk mengukur generalisasi, bukan memilih ulang algoritma. "
            f"Selain RMSE, penelitian ini juga membahas MAE, MSE, R², residual, dan "
            f"perbedaan kesalahan menurut kelompok harga. Model terpilih akhirnya "
            f"digunakan pada dashboard sebagai informasi estimasi, bukan penentuan harga transaksi resmi."
        )

    st.subheader("Kesiapan uji fungsional dashboard")
    st.dataframe(pd.DataFrame([
        ["KF-01", "Tujuh karakteristik rumah tersedia di formulir", "Periksa input"],
        ["KF-02", "Input kosong/tidak sah ditangani", "Coba nilai batas"],
        ["KF-03", "Prediksi berasal dari pipeline tersimpan", "Jalankan prediksi"],
        ["KF-04", "Model terpilih dan metrik ditampilkan", "Buka perbandingan"],
        ["KF-05", "Keterbatasan estimasi dijelaskan", "Baca catatan hasil"],
    ], columns=["Kode", "Kebutuhan BAB III", "Cara uji"]), use_container_width=True, hide_index=True)

st.markdown(
    '<div class="footer">'
    f'<b>{html.escape(PENULIS)} · NPM {NPM}</b> · Skripsi Teknik Informatika, Universitas Langlangbuana'
    '<br>Foto latar: <a href="https://unsplash.com/photos/a-view-of-a-city-with-tall-buildings-2LZQGRcM0_c" '
    'target="_blank">Unsplash</a> · Harga yang ditampilkan merupakan estimasi harga penawaran listing, bukan harga transaksi.'
    '</div>', unsafe_allow_html=True,
)
