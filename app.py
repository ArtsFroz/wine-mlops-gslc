import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Wine Quality Classifier", layout="centered", initial_sidebar_state="auto")
st.title("🍷 Wine Quality Classifier")
st.markdown("Prediksi **good (1)** vs **not_good (0)** untuk Wine Quality (red).")

# --- MEMUAT ARTEFAK MODEL (SESUAI KODE ASLI) ---
WORKDIR = Path(".")
MODEL_PATH = WORKDIR / "model.pkl"
META_PATH = WORKDIR / "model_meta.json"

@st.cache_resource
def load_artifacts():
    """Memuat model dan metadata, di-cache agar efisien."""
    try:
        pipe = joblib.load(MODEL_PATH)
        with open(META_PATH) as f:
            meta = json.load(f)
        return pipe, meta
    except FileNotFoundError:
        st.error(f"Error: Pastikan file 'model.pkl' dan 'model_meta.json' ada di direktori yang sama.")
        st.stop()

pipe, meta = load_artifacts()
cols = meta.get("feature_cols", [])

# --- BAGIAN INPUT PENGGUNA (SESUAI KODE ASLI) ---
st.subheader("📝 Masukkan Nilai Fitur Anggur")
with st.form("input_form"):
    c = st.columns(2)
    vals = {}
    defaults = {
        "fixed acidity": 8.3, "volatile acidity": 0.5, "citric acid": 0.3,
        "residual sugar": 2.5, "chlorides": 0.08, "free sulfur dioxide": 15.0,
        "total sulfur dioxide": 46.0, "density": 0.9970, "pH": 3.3,
        "sulphates": 0.65, "alcohol": 10.2
    }
    for i, col in enumerate(cols):
        with c[i % 2]:
            vals[col] = st.number_input(
                label=col.replace("_", " ").title(),
                value=float(defaults.get(col, 0.0)),
                key=col
            )
    
    submitted = st.form_submit_button("Analisis & Prediksi Kualitas")


# --- BAGIAN OUTPUT YANG TELAH DIPERBARUI SECARA TOTAL ---
if submitted:
    # 1. Lakukan prediksi (logika sama)
    X = pd.DataFrame([vals], columns=cols)
    pred_raw = int(pipe.predict(X)[0])
    
    # Dapatkan probabilitas (dengan error handling)
    try:
        proba = pipe.predict_proba(X)[0]
        prob_good = proba[1]  # Probabilitas untuk kelas 'baik' (1)
    except Exception:
        prob_good = None

    # 2. Tampilkan hasil dengan UI yang lebih baik
    st.markdown("---")
    st.subheader("📈 Hasil Analisis & Prediksi")

    pred_label = "Kualitas Baik" if pred_raw == 1 else "Kualitas Buruk"
    
    # Menghitung skor kepercayaan berdasarkan kelas yang diprediksi
    if prob_good is not None:
        confidence_score = prob_good if pred_raw == 1 else (1 - prob_good)
    else:
        confidence_score = None

    # Gunakan kolom untuk layout yang lebih rapi
    col1, col2 = st.columns(2)

    with col1:
        # Gunakan alert box untuk hasil yang menonjol
        if pred_label == "Kualitas Baik":
            st.success(f"**Prediksi: {pred_label}** 👍", icon="✅")
        else:
            st.warning(f"**Prediksi: {pred_label}** 👎", icon="⚠️")
        
        st.write(f"Model memprediksi bahwa anggur dengan karakteristik ini memiliki **{pred_label.lower()}**.")

    with col2:
        # Gunakan metric untuk skor kepercayaan
        if confidence_score is not None:
            st.metric(label="Tingkat Kepercayaan Model", value=f"{confidence_score:.2%}")
            st.progress(confidence_score)
        else:
            # Tampilan jika probabilitas tidak tersedia
            st.info("Probabilitas tidak tersedia untuk model ini.", icon="ℹ️")

    # Gunakan expander untuk menyembunyikan detail dan menjaga tampilan tetap bersih
    with st.expander("Lihat Rincian Prediksi"):
        st.write("**Nilai Input Anda:**")
        st.dataframe(X)
        if prob_good is not None:
            st.write("**Probabilitas Mentah:**")
            st.write(f"- Probabilitas Kualitas Baik (1): **{prob_good:.4f}**")
            st.write(f"- Probabilitas Kualitas Buruk (0): **{1 - prob_good:.4f}**")
        st.write(f"**Kelas Prediksi Mentah:** `{pred_raw}`")

st.markdown("---")
