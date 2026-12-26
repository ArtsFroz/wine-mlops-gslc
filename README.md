# Wine Quality Classifier

Aplikasi web yang memprediksi apakah kualitas red wine tergolong baik (skor 6 ke atas) dari 11 hasil uji kimianya. Proyek ini saya buat untuk tugas mata kuliah MLOps (Oktober 2025), dengan fokus pada cara membawa model dari notebook sampai menjadi aplikasi yang bisa dijalankan di Docker.

## Alur

```
winequality-red.csv
  -> praproses (imputasi median, StandardScaler)
  -> latih Logistic Regression dan Random Forest, pilih F1 tertinggi
  -> catat model terpilih di MLflow
  -> model.pkl (praproses dan model dalam satu Pipeline)
  -> aplikasi Streamlit
  -> Dockerfile dan workflow GitHub Actions untuk membangun image
```

Praproses dan model disimpan dalam satu `Pipeline` scikit-learn, sehingga aplikasi mengolah input dengan cara yang sama seperti saat pelatihan.

## Hasil

Data dibagi 80/20 dengan stratifikasi dan seed 42.

| Model | Data uji | Akurasi | F1 (kelas baik) |
|---|---|---|---|
| Logistic Regression | 320 | 74,69% | 0,7477 |
| Random Forest (dipakai) | 320 | 80,63% | 0,8166 |
| **Random Forest, tanpa salinan** | **240** | **74,17%** | **0,7373** |

Baris terakhir adalah angka yang lebih jujur. Dataset ini punya 240 baris duplikat dari 1.599 baris, dan 80 dari 320 data uji ternyata juga ada di data latih. Setelah 80 baris itu dikeluarkan, akurasinya turun. Perhitungannya ada di `cek_duplikat.py`, dan hasilnya di `cek_duplikat.log`.

## Cara menjalankan

Butuh Python 3.11.

```bash
git clone https://github.com/ArtsFroz/wine-mlops-gslc.git
cd wine-mlops-gslc
pip install -r requirements.txt
streamlit run app.py
```

Atau dengan Docker:

```bash
docker build -t wine-mlops .
docker run --rm -p 8501:8501 wine-mlops
```

Buka http://localhost:8501, isi 11 nilai fitur, lalu tekan tombol prediksi.

## Isi repo

| Berkas | Isi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `model.pkl` | Pipeline praproses dan Random Forest (300 pohon) |
| `model_meta.json` | Urutan 11 fitur input |
| `Dockerfile` | Image aplikasi |
| `.github/workflows/build-deploy.yml` | Workflow untuk membangun image dan mengirimnya ke GitHub Container Registry pada setiap push ke `main` |
| `cek_duplikat.py`, `cek_duplikat.log` | Pengecekan duplikat dan hasilnya |

## Data

[Wine Quality, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality), bagian red wine: 1.599 baris, 855 baik dan 744 tidak baik. Datanya tidak disertakan di repo ini.

## Batasan

- Duplikat belum dibuang sebelum pelatihan. Perbaikan yang benar adalah membuang duplikat, membagi ulang data, lalu melatih ulang.
- Model dipilih memakai data uji yang sama dengan yang dilaporkan, sehingga hasilnya bisa terlalu optimistis.
- `model.pkl` dibuat dengan scikit-learn 1.7.2, sedangkan `requirements.txt` memakai 1.5.1. Akurasi dan F1-nya sama saat dicek, tapi muncul peringatan versi.
- Notebook pelatihan dan catatan MLflow belum disertakan di repo ini.
- Workflow hanya membangun image. Belum ada pengujian otomatis, pemantauan model, atau pelatihan ulang otomatis.
