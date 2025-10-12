
import streamlit as st
import pandas as pd
import numpy as np
import joblib, json
from pathlib import Path

st.set_page_config(page_title="Wine Quality Classifier", layout="centered")
st.title("🍷 Wine Quality Classifier")
st.markdown("Prediksi **good (1)** vs **not_good (0)** untuk Wine Quality (red).")

WORKDIR = Path(".")
MODEL_PATH = WORKDIR / "model.pkl"
META_PATH  = WORKDIR / "model_meta.json"

@st.cache_resource
def load_artifacts():
    pipe = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    return pipe, meta

pipe, meta = load_artifacts()
cols = meta.get("feature_cols", [])

st.subheader("Input fitur")
with st.form("f"):
    c = st.columns(2)
    vals = {}
    defaults = {
        "fixed acidity": 8.3,
        "volatile acidity": 0.5,
        "citric acid": 0.3,
        "residual sugar": 2.5,
        "chlorides": 0.08,
        "free sulfur dioxide": 15.0,
        "total sulfur dioxide": 46.0,
        "density": 0.9970,
        "pH": 3.3,
        "sulphates": 0.65,
        "alcohol": 10.2
    }
    for i, col in enumerate(cols):
        with c[i%2]:
            vals[col] = st.number_input(col, value=float(defaults.get(col, 0.0)))
    s = st.form_submit_button("Predict")

if s:
    X = pd.DataFrame([vals], columns=cols)
    pred = int(pipe.predict(X)[0])
    proba = None
    try:
        proba = float(pipe.predict_proba(X)[0][1])
    except Exception:
        pass
    st.markdown("---")
    st.write("**Predicted class:**", pred)
    if proba is not None:
        st.write("**Prob(good=1):**", round(proba, 4))

st.caption("Jalankan: streamlit run app.py")
