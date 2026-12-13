# Klasifikasi Tingkat Produktivitas Panen Padi di Indonesia (2019-2024)

Proyek Machine Learning tabular untuk mengklasifikasikan tingkat produktivitas panen padi per provinsi di Indonesia (`Rendah`, `Sedang`, `Tinggi`) berdasarkan data pertanian resmi BPS (era metode KSA) dan data agro-iklim terbuka NASA POWER.

---

## 1. Status Fase Proyek

| Fase | Nama Tahap | Output Utama | Status |
| :--- | :--- | :--- | :--- |
| **Fase 0** | Setup Proyek & Environment | Struktur repo, `.gitignore`, `.venv`, `requirements.txt` | Selesai |
| **Fase 1** | Problem Framing & Use Case | Definisi target produktivitas (ku/ha), 3 kelas, metrik Macro-F1 & Recall Rendah | Selesai |
| **Fase 2** | Akuisisi & Pipeline Data | `clean_bps.py`, `fetch_climate.py`, `dataset_padi_iklim_2019_2024.csv` (212 baris) | Selesai |
| **Fase 3** | Data Audit, EDA & Dokumentasi | `audit_eda.py`, 2 grafik EDA, `DATASET_CARD.md`, `DATA_DICTIONARY.md` | Selesai |
| **Fase 4-5** | Split Kronologis, Baseline & CV Modeling | `train_cv.py`, perbandingan 2 baseline vs 3 model (2019-2023), `EXPERIMENT_LOG.md` | **Selesai (Fase Saat Ini)** |
| **Fase 6** | Evaluasi Final (Test Set 2024) & Error Analysis | `evaluate_test.py`, Confusion Matrix, feature importance, `model_card.md`, model `.joblib` | Berikutnya |
| **Fase 7** | Packaging & Antarmuka Prediksi (Opsional) | Script inferensi / dashboard interaktif | Opsional |

---

## 2. Struktur Folder Proyek

```text
MESIN-LEARNING-ANGGREK-MEKAR/
├── .gitignore
├── README.md
├── requirements.txt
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
│   └── EXPERIMENT_LOG.md                    # Catatan eksperimen CV & analisis perbandingan model
├── reports/
│   ├── cv_config.json                       # Konfigurasi seed, fold, dan skenario CV
│   ├── cv_fold_details.csv                  # Metrik detail per tahun validasi (2021-2023)
│   ├── cv_summary.csv                       # Ringkasan rata-rata metrik CV antar model
│   └── figures/
│       ├── 01_climate_by_class_train.png    # Sebaran fitur iklim per kelas (2019-2023)
│       ├── 02_correlation_heatmap_train.png # Korelasi Spearman fitur vs produktivitas (2019-2023)
│       └── 03_cv_macro_f1_comparison.png    # Grafik perbandingan Macro-F1 CV vs Baseline
└── src/
    ├── data/
    │   ├── clean_bps.py                     # Pipeline pembersihan CSV BPS
    │   ├── fetch_climate.py                 # Pipeline tarik iklim NASA POWER & penggabungan
    │   └── audit_eda.py                     # Audit integritas data & EDA khusus 2019-2023
    ├── models/
    │   └── train_cv.py                      # Expanding Window CV (2019-2023) anti-leakage
    └── inference/                           # (Fase 7) Script prediksi model terpilih
