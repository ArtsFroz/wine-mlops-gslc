import streamlit as st
import pandas as pd
import joblib
import json
import os
from typing import Tuple, Dict, List

# --- Konfigurasi Halaman & Path ---
st.set_page_config(
    page_title="Prediktor Kualitas Anggur",
    page_icon="🍷",
    layout="wide"
)

# Tentukan path ke artefak model
ARTIFACTS_DIR = 'artifacts'
MODEL_PATH = os.path.join(ARTIFACTS_DIR, 'wine_pipeline.pkl')
META_PATH = os.path.join(ARTIFACTS_DIR, 'model_meta.json')

# --- Fungsi untuk Memuat Model ---
@st.cache_resource
def load_artifacts() -> Tuple[joblib.numpy_pickle.NumpyArrayWrapper, Dict]:
    """
    Memuat pipeline model dan metadata dari file.
    Menggunakan cache Streamlit agar tidak perlu memuat ulang setiap kali ada interaksi.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
        st.error("File model atau metadata tidak ditemukan. Jalankan `create_pipeline.py` terlebih dahulu.")
        st.stop()
        
    pipeline = joblib.load(MODEL_PATH)
    with open(META_PATH, 'r') as f:
        meta = json.load(f)
    return pipeline, meta

# Memuat artefak
pipeline, meta = load_artifacts()
feature_cols: List[str] = meta.get("feature_cols", [])

# --- UI Sidebar untuk Input Pengguna ---
st.sidebar.header("Masukkan Karakteristik Anggur:")
st.sidebar.markdown("Gunakan slider di bawah ini untuk memasukkan nilai fitur anggur yang ingin Anda prediksi.")

input_values = {}
# Nilai default bisa diambil dari rata-rata atau median dataset
defaults = {
    "fixed acidity": (4.6, 15.9, 8.3),
    "volatile acidity": (0.12, 1.58, 0.52),
    "citric acid": (0.0, 1.0, 0.27),
    "residual sugar": (0.9, 15.5, 2.5),
    "chlorides": (0.012, 0.611, 0.087),
    "free sulfur dioxide": (1.0, 72.0, 15.0),
    "total sulfur dioxide": (6.0, 289.0, 46.0),
    "density": (0.99, 1.004, 0.997),
    "pH": (2.74, 4.01, 3.31),
    "sulphates": (0.33, 2.0, 0.65),
    "alcohol": (8.4, 14.9, 10.4)
}

for col in feature_cols:
    min_val, max_val, default_val = defaults.get(col, (0.0, 100.0, 50.0))
    input_values[col] = st.sidebar.slider(
        label=col.replace('_', ' ').title(),
        min_value=min_val,
        max_value=max_val,
        value=default_val,
        step=0.01 if max_val < 2 else 0.1
    )

# --- Halaman Utama untuk Menampilkan Hasil ---
st.title("🍷 Prediktor Kualitas Anggur Merah")
st.markdown(
    """
    Selamat datang di aplikasi prediksi kualitas anggur! Aplikasi ini menggunakan model *Random Forest*
    untuk mengklasifikasikan anggur merah sebagai kualitas **Baik (1)** atau **Buruk (0)**.
    """
)
st.markdown("---")

# Tombol untuk memicu prediksi
predict_button = st.sidebar.button("Prediksi Kualitas", use_container_width=True, type="primary")

if predict_button:
    # 1. Ubah input menjadi DataFrame
    X_new = pd.DataFrame([input_values], columns=feature_cols)

    # 2. Lakukan prediksi
    pred_class_raw = pipeline.predict(X_new)[0]
    pred_proba = pipeline.predict_proba(X_new)[0]

    # 3. Tentukan label dan probabilitas
    pred_label = "Kualitas Baik" if pred_class_raw == 1 else "Kualitas Buruk"
    confidence_score = pred_proba[1] if pred_class_raw == 1 else pred_proba[0]
    
    # 4. Tampilkan hasil dengan UI yang lebih baik
    st.header("Hasil Prediksi:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if pred_label == "Kualitas Baik":
            st.success(f"**{pred_label}** 👍")
        else:
            st.warning(f"**{pred_label}** 👎")
            
        st.write(f"Model memprediksi bahwa anggur dengan karakteristik ini memiliki **{pred_label.lower()}**.")
    
    with col2:
        st.metric(label="Tingkat Kepercayaan Model", value=f"{confidence_score:.2%}")
        st.progress(confidence_score, text=f"{confidence_score:.2%}")

    with st.expander("Lihat Detail Input dan Probabilitas"):
        st.write("Input yang Anda masukkan:")
        st.dataframe(X_new)
        st.write("Probabilitas mentah dari model:")
        st.write({
            "Probabilitas Kualitas Buruk (0)": f"{pred_proba[0]:.2%}",
            "Probabilitas Kualitas Baik (1)": f"{pred_proba[1]:.2%}"
        })
else:
    st.info("Silakan atur nilai di sidebar dan klik tombol 'Prediksi Kualitas' untuk melihat hasilnya.")

st.sidebar.markdown("---")
