# Klasifikasi Tingkat Produktivitas Panen Padi di Indonesia (2019-2024)

Proyek Machine Learning tabular end-to-end untuk mengklasifikasikan tingkat produktivitas panen padi per provinsi di Indonesia (`Rendah`, `Sedang`, `Tinggi`) menggunakan data resmi Badan Pusat Statistik (BPS, era metode KSA) dan data agro-iklim terbuka NASA POWER.

---

## 1. Status Fase Proyek

| Fase | Nama Tahap | Output Utama | Status |
| :--- | :--- | :--- | :--- |
| **Fase 0** | Setup Proyek & Environment | Struktur repo, `.gitignore`, `.venv`, `requirements.txt` | Selesai |
| **Fase 1** | Problem Framing & Use Case | Definisi target produktivitas (ku/ha), 3 kelas, metrik Macro-F1 & Recall Rendah | Selesai |
| **Fase 2** | Akuisisi & Pipeline Data | `clean_bps.py`, `fetch_climate.py`, `dataset_padi_iklim_2019_2024.csv` (212 baris) | Selesai |
| **Fase 3** | Data Audit, EDA & Dokumentasi | `audit_eda.py`, 2 grafik EDA, `DATASET_CARD.md`, `DATA_DICTIONARY.md` | Selesai |
| **Fase 4-5** | Split Kronologis, Baseline & CV Modeling | `train_cv.py`, validasi 2019-2023, `EXPERIMENT_LOG.md` | Selesai |
| **Fase 6** | Evaluasi Final (Test Set 2024) & Model Card | `evaluate_test.py`, artefak `.joblib`, error analysis, `model_card.md` | **Selesai (Fase Saat Ini)** |
| **Fase 7** | Antarmuka Prediksi / Inferensi (Opsional) | `src/inference/predict.py` atau dashboard interaktif | Opsional |

---

## 2. Struktur Folder Proyek

```text
MESIN-LEARNING-ANGGREK-MEKAR/
├── .gitignore
├── README.md
├── requirements.txt
├── artifacts/
│   ├── rf_padi_iklim_lag1_v1.joblib         # Model utama (RandomForest: Iklim + Region + Lag-1)
│   ├── lr_padi_iklim_region_v1.joblib       # Model cold-start (LogisticRegression: Iklim + Region)
│   └── model_metadata.json                  # Versi library, fitur, seed, dan ringkasan metrik
├── data/
│   ├── raw/                                 # 6 file CSV asli BPS (2019-2024), tidak diubah
│   └── processed/
│       ├── province_coords.csv              # Pemetaan 38 provinsi ke titik sentra padi
│       ├── bps_padi_clean_2019_2024.csv     # Data BPS bersih + fitur lag-1 + label kelas
│       ├── climate_nasa_power_2019_2024.csv # Data iklim tahunan NASA POWER (38 provinsi)
│       └── dataset_padi_iklim_2019_2024.csv # Dataset gabungan final (212 baris x 19 kolom)
├── docs/
│   ├── DATASET_CARD.md                      # Asal data, lisensi, cakupan, dan batasan
│   ├── DATA_DICTIONARY.md                   # Definisi seluruh 19 kolom dan aturan anti-leakage
│   └── EXPERIMENT_LOG.md                    # Catatan eksperimen CV (2019-2023)
├── reports/
│   ├── cv_config.json                       # Konfigurasi Expanding Window CV
│   ├── cv_fold_details.csv                  # Metrik detail per tahun validasi (2021-2023)
│   ├── cv_summary.csv                       # Ringkasan rata-rata metrik CV antar model
│   ├── test_2024_metrics.csv                # Perbandingan metrik final pada Test Set 2024
│   ├── test_2024_predictions.csv            # Prediksi & probabilitas 38 provinsi tahun 2024
│   ├── test_2024_errors.csv                 # Daftar 7 provinsi salah prediksi pada 2024
│   ├── test_2024_subgroup_region.csv        # Evaluasi akurasi per region pada 2024
│   ├── test_2024_permutation_importance.csv # Kontribusi fitur berbasis penurunan Macro-F1
│   ├── model_card.md                        # Laporan lengkap model, error analysis, & keterbatasan
│   └── figures/
│       ├── 01_climate_by_class_train.png    # Sebaran fitur iklim per kelas (2019-2023)
│       ├── 02_correlation_heatmap_train.png # Korelasi Spearman fitur vs produktivitas (2019-2023)
│       ├── 03_cv_macro_f1_comparison.png    # Perbandingan Macro-F1 CV vs Baseline
│       ├── 04_confusion_matrix_test_2024.png # Confusion Matrix Test Set 2024
│       └── 05_feature_importance_test_2024.png # Permutation Importance Model Utama (2024)
└── src/
    ├── data/
    │   ├── clean_bps.py                     # Pembersihan CSV BPS, fitur lag-1, dan pelabelan
    │   ├── fetch_climate.py                 # Penarikan NASA POWER API & penggabungan data
    │   └── audit_eda.py                     # Audit integritas data & EDA khusus 2019-2023
    ├── models/
    │   ├── train_cv.py                      # Expanding Window CV (2019-2023) anti-leakage
    │   └── evaluate_test.py                 # Training final (2019-2023), evaluasi 2024, export joblib
    └── inference/                           # (Opsional Fase 7) Script prediksi input baru
