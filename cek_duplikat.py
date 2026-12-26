"""Hitung ulang hasil model.pkl, lalu ulangi tanpa baris uji yang juga ada di data latih.

Cara pakai: python cek_duplikat.py winequality-red.csv
"""
import sys

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

df = pd.read_csv(sys.argv[1])
fitur = [k for k in df.columns if k != "quality"]
X, y = df[fitur], (df["quality"] >= 6).astype(int)

# Pembagian data yang sama dengan notebook pelatihan
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
tebakan = joblib.load("model.pkl").predict(X_uji)


def tulis(nama, benar, tebak):
    print(
        f"{nama}: n={len(benar)}, akurasi={accuracy_score(benar, tebak):.4f}, "
        f"F1={f1_score(benar, tebak):.4f}, tebak kelas terbanyak={max(benar.mean(), 1 - benar.mean()):.4f}"
    )


baris_latih = set(map(tuple, X_latih.values))
baru = [tuple(b) not in baris_latih for b in X_uji.values]

print(f"Baris duplikat di dataset: {df.duplicated().sum()} dari {len(df)}")
tulis("Semua data uji", y_uji, tebakan)
tulis("Tanpa salinan data latih", y_uji[baru], tebakan[baru])
