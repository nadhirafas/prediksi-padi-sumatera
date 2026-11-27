import os
import pickle
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

st.set_page_config(
    page_title="Prediksi Produksi Padi Sumatera",
    page_icon="🌾",
    layout="wide",
)

st.markdown(
    """
    <style>
        /* Latar Belakang Utama Warm Cream (#FCF9EC) */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #FCF9EC !important;
            color: #00105B !important;
        }

        /* Badge Model di Header */
        .model-badge {
            background-color: #FFFFFF;
            border: 1.5px solid #C9B5E0;
            color: #00105B;
            padding: 8px 16px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 700;
            display: inline-block;
            box-shadow: 0 2px 6px rgba(0, 16, 91, 0.05);
        }
        .model-badge span {
            color: #6061B6;
        }

        /* Kartu KPI Ringkasan */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1.5px solid #C9B5E0;
            border-radius: 14px;
            padding: 18px 22px;
            box-shadow: 0 3px 10px rgba(0, 16, 91, 0.04);
        }
        .kpi-label {
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 0.6px;
            color: #6061B6;
            text-transform: uppercase;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 26px;
            font-weight: 800;
            color: #00105B;
            margin-bottom: 4px;
        }
        .kpi-sub {
            font-size: 12.5px;
            color: #6061B6;
        }

        /* Kontainer Form & Kartu Grafik */
        [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border-color: #C9B5E0 !important;
            border-radius: 14px !important;
        }

        /* Label Input agar Kontras dan Terbaca Jelas */
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {
            color: #00105B !important;
            font-weight: 600 !important;
            font-size: 13.5px !important;
        }

        /* Kotak Input & Dropdown dengan Latar Warm Cream dan Teks Deep Navy */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background-color: #FCF9EC !important;
            border-color: #C9B5E0 !important;
            color: #00105B !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input {
            color: #00105B !important;
            -webkit-text-fill-color: #00105B !important;
            font-weight: 600 !important;
        }
        div[data-baseweb="input"] button {
            background-color: #EFE9FA !important;
            color: #00105B !important;
        }

        /* Tombol Skenario Cepat (Soft Lilac #C9B5E0, Teks #00105B) */
        div.stButton > button {
            background-color: #C9B5E0 !important;
            border: 1px solid #6061B6 !important;
            border-radius: 8px !important;
            padding: 0.4rem 0.6rem !important;
            transition: all 0.2s ease;
        }
        div.stButton > button p {
            color: #00105B !important;
            font-weight: 700 !important;
            font-size: 12.5px !important;
        }
        div.stButton > button:hover {
            background-color: #6061B6 !important;
        }
        div.stButton > button:hover p {
            color: #FCF9EC !important;
        }

        /* Tombol Submit Utama (Deep Navy #00105B, Teks Warm Cream #FCF9EC) */
        div[data-testid="stFormSubmitButton"] > button {
            background-color: #00105B !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.65rem 1rem !important;
            margin-top: 8px !important;
            transition: all 0.2s ease;
        }
        div[data-testid="stFormSubmitButton"] > button p {
            color: #FCF9EC !important;
            font-weight: 700 !important;
            font-size: 14.5px !important;
        }
        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: #6061B6 !important;
        }
        div[data-testid="stFormSubmitButton"] > button:hover p {
            color: #FFFFFF !important;
        }

        /* Kotak Hasil Prediksi */
        .result-box {
            background-color: #C9B5E0;
            border: 1.5px solid #6061B6;
            border-radius: 14px;
            padding: 18px 20px;
            margin-top: 14px;
        }
        .result-header {
            display: flex;
            justify-content: space-between;
            font-size: 11.5px;
            font-weight: 800;
            letter-spacing: 0.7px;
            text-transform: uppercase;
            color: #00105B;
        }
        .result-value {
            font-size: 28px;
            font-weight: 800;
            color: #00105B;
            margin-top: 4px;
        }
        .result-value span {
            font-size: 15px;
            font-weight: 700;
            color: #6061B6;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# 3. Load Dataset & Artefak Model dengan Cache
@st.cache_data
def load_dataset():
    dataset_path = os.path.join("dataset", "Data_Tanaman_Padi_Sumatera_version_1.csv")
    return pd.read_csv(dataset_path)

@st.cache_resource
def load_artifacts():
    with open(os.path.join("model", "best_model.pkl"), "rb") as f:
        model_data = pickle.load(f)
    with open(os.path.join("model", "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)
    with open(os.path.join("model", "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return model_data["model"], model_data["name"], le, scaler

df = load_dataset()
model, model_name, le, scaler = load_artifacts()
provinsi_list = sorted(df["Provinsi"].unique().tolist())

# 4. Manajemen Session State & Skenario Cepat
DEFAULTS = {
    "provinsi": "Aceh",
    "tahun": 2021,
    "luas_panen": 374350.0,
    "curah_hujan": 2452.5,
    "kelembapan": 80.95,
    "suhu": 26.8,
}

SCENARIOS = {
    "Sumut Optimal": {
        "provinsi": "Sumatera Utara",
        "tahun": 2021,
        "luas_panen": 750000.0,
        "curah_hujan": 2300.0,
        "kelembapan": 82.0,
        "suhu": 26.5,
    },
    "Sumsel Tinggi": {
        "provinsi": "Sumatera Selatan",
        "tahun": 2021,
        "luas_panen": 820000.0,
        "curah_hujan": 2500.0,
        "kelembapan": 81.5,
        "suhu": 27.0,
    },
    "Lampung": {
        "provinsi": "Lampung",
        "tahun": 2021,
        "luas_panen": 540000.0,
        "curah_hujan": 2100.0,
        "kelembapan": 80.0,
        "suhu": 27.2,
    },
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

# 5. Header Dashboard
head_left, head_right = st.columns([4, 1.2])
with head_left:
    st.markdown(
        "<h2 style='color:#00105B; margin-bottom:0;'>🌾 AgriCast Sumatera <span style='color:#6061B6; font-size:18px; font-weight:500;'>/ Prediksi Produksi Padi (1993–2020)</span></h2>",
        unsafe_allow_html=True,
    )
with head_right:
    st.markdown(
        f"<div style='text-align:right; padding-top:10px;'><div class='model-badge'>● Model: <span>{model_name}</span></div></div>",
        unsafe_allow_html=True,
    )

st.write("")

# 6. Kartu Ringkasan Dataset (KPI)
total_data = len(df)
avg_produksi = df["Produksi"].mean()
max_row = df.loc[df["Produksi"].idxmax()]
top_provinsi = f"{max_row['Provinsi']} ({int(max_row['Tahun'])})"
max_produksi_val = max_row["Produksi"]

kpi1, kpi2, kpi3 = st.columns(3)
with kpi1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Cakupan Dataset</div>
            <div class="kpi-value">{total_data} <span style="font-size:15px; font-weight:600; color:#6061B6;">observasi</span></div>
            <div class="kpi-sub">8 provinsi di Sumatera rentang 28 tahun</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with kpi2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Rata-Rata Produksi Tahunan</div>
            <div class="kpi-value">{avg_produksi:,.2f} <span style="font-size:15px; font-weight:600; color:#6061B6;">ton</span></div>
            <div class="kpi-sub">Mean produksi per provinsi per tahun</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with kpi3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Rekor Produksi Tertinggi</div>
            <div class="kpi-value">{max_produksi_val:,.2f} <span style="font-size:15px; font-weight:600; color:#6061B6;">ton</span></div>
            <div class="kpi-sub">Tercatat di <b>{top_provinsi}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# 7. Layout Utama: Simulator Prediksi (Kiri) & Visualisasi Historis (Kanan)
left_col, right_col = st.columns([1.05, 1.45], gap="large")

with left_col:
    st.markdown("<h3 style='color:#00105B; margin-bottom:2px;'>Simulator Prediksi</h3>", unsafe_allow_html=True)
    st.markdown("<p style='color:#6061B6; font-size:13.5px; margin-bottom:12px;'>Masukkan parameter agroklimat dan luas lahan untuk menghitung estimasi panen.</p>", unsafe_allow_html=True)

    # Tombol Skenario Cepat
    st.markdown("<p style='font-size:11.5px; font-weight:700; color:#6061B6; letter-spacing:0.5px; margin-bottom:6px;'>SKENARIO CEPAT:</p>", unsafe_allow_html=True)
    sc1, sc2, sc3, sc4 = st.columns(4)
    if sc1.button("Sumut Optimal", use_container_width=True):
        for k, v in SCENARIOS["Sumut Optimal"].items():
            st.session_state[k] = v
        st.rerun()
    if sc2.button("Sumsel Tinggi", use_container_width=True):
        for k, v in SCENARIOS["Sumsel Tinggi"].items():
            st.session_state[k] = v
        st.rerun()
    if sc3.button("Lampung", use_container_width=True):
        for k, v in SCENARIOS["Lampung"].items():
            st.session_state[k] = v
        st.rerun()
    if sc4.button("Reset", use_container_width=True):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()

    # Formulir Input Parameter
    with st.form("prediction_form"):
        provinsi = st.selectbox(
            "Provinsi",
            options=provinsi_list,
            index=provinsi_list.index(st.session_state["provinsi"]),
            key="provinsi",
        )

        f1, f2 = st.columns(2)
        with f1:
            tahun = st.number_input("Tahun", min_value=1993, max_value=2050, value=int(st.session_state["tahun"]), step=1, key="tahun")
            curah_hujan = st.number_input("Curah Hujan (mm)", min_value=0.0, value=float(st.session_state["curah_hujan"]), step=0.1, format="%.2f", key="curah_hujan")
            suhu = st.number_input("Suhu (°C)", min_value=10.0, max_value=45.0, value=float(st.session_state["suhu"]), step=0.1, format="%.2f", key="suhu")
        with f2:
            luas_panen = st.number_input("Luas Panen (Ha)", min_value=0.0, value=float(st.session_state["luas_panen"]), step=1.0, format="%.1f", key="luas_panen")
            kelembapan = st.number_input("Kelembapan (%)", min_value=0.0, max_value=100.0, value=float(st.session_state["kelembapan"]), step=0.05, format="%.2f", key="kelembapan")

        submitted = st.form_submit_button("Jalankan Prediksi", use_container_width=True)

    # Inferensi & Hasil Prediksi
    if submitted:
        with st.spinner("Menghitung estimasi produksi..."):
            prov_encoded = le.transform([provinsi])[0]
            features = np.array([[prov_encoded, tahun, luas_panen, curah_hujan, kelembapan, suhu]])

            if model_name in ["KNN", "MLP"]:
                features = scaler.transform(features)

            pred_result = float(model.predict(features)[0])

        st.markdown(
            f"""
            <div class="result-box">
                <div class="result-header">
                    <span>ESTIMASI HASIL ({provinsi.upper()})</span>
                    <span>{tahun}</span>
                </div>
                <div class="result-value">{pred_result:,.2f} <span>Ton</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Ringkasan Parameter Masukan"):
            st.write({
                "Provinsi": provinsi,
                "Tahun": tahun,
                "Luas Panen (Ha)": luas_panen,
                "Curah Hujan (mm)": curah_hujan,
                "Kelembapan (%)": kelembapan,
                "Suhu Rata-rata (°C)": suhu,
                "Model Digunakan": model_name,
            })

with right_col:
    # Grafik 1: Rata-rata Produksi per Provinsi
    with st.container(border=True):
        st.markdown("<h4 style='color:#00105B; margin-bottom:2px;'>Distribusi Rata-Rata Produksi per Provinsi</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color:#6061B6; font-size:13px; margin-bottom:10px;'>Perbandingan volume produksi tahunan antar wilayah (Ton)</p>", unsafe_allow_html=True)

        prov_group = (
            df.groupby("Provinsi")["Produksi"]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        palette_bars = ["#00105B", "#2D3485", "#6061B6", "#7E7CC4", "#9C96D2", "#B5A8DA", "#C9B5E0", "#D8C8EA"]
        prov_group["Warna"] = palette_bars[: len(prov_group)]

        bar_chart = (
            alt.Chart(prov_group)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Provinsi:N", sort=None, title=None, axis=alt.Axis(labelAngle=-25, labelColor="#00105B")),
                y=alt.Y("Produksi:Q", title="Produksi (Ton)", axis=alt.Axis(labelColor="#6061B6", titleColor="#6061B6", gridColor="#EFEAF6")),
                color=alt.Color("Warna:N", scale=None, legend=None),
                tooltip=[
                    alt.Tooltip("Provinsi:N", title="Provinsi"),
                    alt.Tooltip("Produksi:Q", title="Rata-rata (Ton)", format=",.2f"),
                ],
            )
            .properties(height=240, background="#FFFFFF")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(bar_chart, use_container_width=True)

    st.write("")

    # Grafik 2: Tren Agregat Produksi Padi Sumatera
    with st.container(border=True):
        st.markdown("<h4 style='color:#00105B; margin-bottom:2px;'>Tren Agregat Produksi Padi Sumatera</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color:#6061B6; font-size:13px; margin-bottom:10px;'>Akumulasi produksi seluruh provinsi dari tahun 1993 hingga 2020 (Ton)</p>", unsafe_allow_html=True)

        year_group = df.groupby("Tahun")["Produksi"].sum().reset_index()

        base_line = alt.Chart(year_group).encode(
            x=alt.X(
                "Tahun:O",
                title=None,
                axis=alt.Axis(
                    labelAngle=0,
                    values=[1993, 1996, 1999, 2002, 2005, 2008, 2011, 2014, 2017, 2020],
                    labelColor="#00105B",
                ),
            ),
            y=alt.Y(
                "Produksi:Q",
                title="Total Produksi (Ton)",
                axis=alt.Axis(labelColor="#6061B6", titleColor="#6061B6", gridColor="#EFEAF6"),
            ),
            tooltip=[
                alt.Tooltip("Tahun:O", title="Tahun"),
                alt.Tooltip("Produksi:Q", title="Total Produksi (Ton)", format=",.2f"),
            ],
        )

        area_chart = base_line.mark_area(
            line={"color": "#00105B", "width": 2.5},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="#C9B5E0", offset=0),
                    alt.GradientStop(color="#FFFFFF", offset=1),
                ],
                x1=1, x2=1, y1=1, y2=0,
            ),
        )

        points = base_line.mark_circle(color="#00105B", size=45)

        combined_chart = (
            (area_chart + points)
            .properties(height=240, background="#FFFFFF")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(combined_chart, use_container_width=True)