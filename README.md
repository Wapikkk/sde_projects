# Placement ML Testbed

Aplikasi web (Python + Streamlit) untuk bereksperimen dengan model prediksi penempatan kerja mahasiswa. Tugas mata kuliah Sains Data Edukasi.

## Menjalankan

Req: Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di <http://localhost:8501>.

## Cara pakai

1. **Sidebar:** pilih data (opsi bawaan `data/collegePlace.csv` atau unggah CSV), kolom target, dan protokol evaluasi.
2. **Data, EDA, Preprocessing:** memeriksa kualitas data, informasi dataset. Tab EDA juga memuat tabel uji chi-square dan Cramer's V tiap fitur terhadap target.
3. **Eksperimen:** pilih model, config hyperparameter atau aktifkan tuning, lalu "Jalankan eksperimen".
4. **Hasil:** leaderboard, uji signifikansi, confusion matrix, ROC, feature importance (grafik serta tabel permutation importance yang bisa diunduh), dan unduhan CSV/JSON.
5. **Prediksi:** pilih data satu mahasiswa untuk melihat prediksi model.
6. **Riwayat:** bandingkan beberapa hasil running sebelumnya dengan konfigurasi yang berbeda.

## Dataset

`data/collegePlace.csv`: 2.966 baris. Target `PlacedOrNot` (1 = diterima kerja).

| Kolom | Keterangan |
|---|---|
| Age | Usia |
| Gender | Jenis kelamin |
| Stream | Jurusan |
| Internships | Jumlah magang |
| CGPA | Nilai kumulatif (bilangan bulat) |
| Hostel | Tinggal di asrama (0/1) |
| HistoryOfBacklogs | Pernah punya mata kuliah tertunda (0/1) |
| PlacedOrNot | Target |

link dataset: https://huggingface.co/datasets/poovarasank/studentplacementpredition

**Catatan kualitas data:** 1.829 baris adalah duplikat. Dataset tidak punya ID mahasiswa, sehingga tidak bisa dipastikan apakah itu salinan data atau mahasiswa berbeda dengan atribut sama.

## Method

- Data uji dibagi terlebih dulu (default 20%).
- Peringkat model memakai F1-macro dari cross-validation berulang pada data training. data training hanya untuk evaluasi akhir.
- Imputasi, scaling, dan encoding berada di dalam `Pipeline`, sehingga hanya di-fit pada data latih.
- Protokol **Grouped (anti-leakage)** memakai `StratifiedGroupKFold` agar profil fitur identik tidak tersebar ke data latih dan uji. Protokol **Stratified acak** tersedia sebagai pembanding.
- Signifikansi: uji Friedman dan Wilcoxon (koreksi Holm). Bersifat indikatif karena fold saling bergantung.

## Model

XGBoost, HistGradient Boosting, Decision Tree, Random Forest, Gradient Boosting, ditambah Naive Bayes sebagai baseline opsional.

Lima model dipilih dari 12 kandidat berdasarkan F1-macro pada protokol grouped (`reports/model_screening.csv`):

```bash
python scripts/screen_models.py
```

Selisih di antara lima teratas kecil dibanding standar deviasinya, jadi urutannya tidak boleh dibaca sebagai keunggulan yang pasti. Penyaringan juga memakai seluruh dataset, termasuk baris yang nantinya menjadi data uji.

## Hasil acuan

Konfigurasi default (seed 42, data uji 20%, 5-fold x 3), model terbaik menurut CV F1:

| Protokol | Dedup | Model terbaik | CV F1 | Test F1 |
|---|---|---|---|---|
| Grouped | tidak | XGBoost | 0.878 | 0.874 |
| Acak | tidak | XGBoost | 0.879 | 0.872 |
| Grouped | ya | XGBoost | 0.824 | 0.843 |
| Acak | ya | HistGradient Boosting | 0.823 | 0.815 |

Untuk kelima model, protokol grouped dan acak memberi skor yang hampir sama. Membuang duplikat menurunkan skor sekitar 0,05, karena ukuran dan komposisi data berubah. Tabel lengkap: `reports/benchmark.csv`.

```bash
python scripts/run_benchmark.py
```

## Arsitektur

```
├── app.py                  running app
├── testbed/
│   ├── config.py             konstanta
│   ├── data.py               pemuatan, validasi, profil data
│   ├── preprocessing.py      ColumnTransformer
│   ├── models.py             registry model dan grid hyperparameter
│   ├── experiment.py         split data, CV, fine-tune, dan eval
│   ├── statistics.py         uji signifikansi
│   ├── plots.py              grafik Plotly
│   └── ui/                   UI Streamlit
├── scripts/                  hasil benchmark
├── tests/                    code test
├── data/                     info dataset
└── reports/                  scripts output
```

Alur dependensi satu arah: `app.py` → `ui/` → logika sesuai input parameter dari user.

## Pengujian

```bash
pip install -r requirements-dev.txt
python -m pytest
```