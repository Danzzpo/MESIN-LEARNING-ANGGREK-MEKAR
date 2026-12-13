# Experiment Log: Klasifikasi Produktivitas Padi Indonesia

Dokumen ini mencatat seluruh eksperimen validasi model secara kronologis agar setiap keputusan pemilihan fitur dan model dapat ditelusuri dan direproduksi.

---

## Eksperimen EXP-01: Baseline & Perbandingan Model Awal (Fase 4-5)

* **Script:** `src/models/train_cv.py`
* **Konfigurasi Tersimpan:** `reports/cv_config.json`
* **Dataset:** `data/processed/dataset_padi_iklim_2019_2024.csv` (khusus tahun `2019-2023`, 174 baris)
* **Test Set Terkunci:** Tahun `2024` (38 baris, belum disentuh)
* **Skema Validasi:** Expanding Window CV (Fold 1: Val 2021, Fold 2: Val 2022, Fold 3: Val 2023)
* **Random Seed:** `42`
* **Metrik Utama:** `Macro-F1` dan `Recall kelas Rendah`

### Ringkasan Hasil Validasi (Rata-rata 3 Fold)

| Peringkat | Skenario Fitur | Model | Macro-F1 (Mean) | Macro-F1 (Std) | Recall Rendah | Accuracy |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `C_Iklim_Region_Lag1` | `RandomForest` | **0.7658** | **0.0349** | 0.9213 | **0.7848** |
| 2 | `C_Iklim_Region_Lag1` | `LogisticRegression` | 0.7634 | 0.0599 | 0.8102 | 0.7740 |
| 3 | `Baseline` | `Persistence_Lag1` | 0.7555 | 0.1512 | 0.8102 | 0.7590 |
| 4 | `B_Iklim_Region` | `LogisticRegression` | 0.7131 | 0.0589 | **0.9259** | 0.7152 |
| 5 | `C_Iklim_Region_Lag1` | `GradientBoosting` | 0.6776 | 0.0462 | 0.9213 | 0.6966 |
| 6 | `B_Iklim_Region` | `RandomForest` | 0.6539 | 0.0472 | 0.9213 | 0.6517 |
| 7 | `B_Iklim_Region` | `GradientBoosting` | 0.6191 | 0.0428 | 0.8472 | 0.6125 |
| 8 | `A_Iklim_Saja` | `RandomForest` | 0.5984 | 0.0155 | 0.8380 | 0.6037 |
| 9 | `A_Iklim_Saja` | `LogisticRegression` | 0.5882 | 0.0518 | 0.7269 | 0.5929 |
| 10 | `A_Iklim_Saja` | `GradientBoosting` | 0.5366 | 0.0765 | 0.8843 | 0.5449 |
| 11 | `Baseline` | `Dummy_Majority` | 0.1735 | 0.0288 | 0.0000 | 0.3550 |

### Detail Macro-F1 per Tahun Validasi

| Skenario | Model | Val 2021 | Val 2022 | Val 2023 |
| :--- | :--- | :---: | :---: | :---: |
| `C_Iklim_Region_Lag1` | `RandomForest` | 0.7671 | 0.8000 | 0.7303 |
| `C_Iklim_Region_Lag1` | `LogisticRegression` | 0.7085 | 0.8274 | 0.7544 |
| `Baseline` | `Persistence_Lag1` | 0.5934 | 0.7803 | 0.8929 |
| `B_Iklim_Region` | `LogisticRegression` | 0.6482 | 0.7278 | 0.7633 |
| `A_Iklim_Saja` | `RandomForest` | 0.5832 | 0.6143 | 0.5978 |
| `Baseline` | `Dummy_Majority` | 0.1630 | 0.1515 | 0.2061 |

### Analisis & Catatan Teknis
1. **Keunggulan vs Baseline:** `RandomForest (C_Iklim_Region_Lag1)` hanya unggul `+0.0103` pada rata-rata Macro-F1 dibanding `Persistence_Lag1`, tetapi jauh lebih stabil antar-tahun (`std 0.0349` vs `0.1512`) dan unggul `+0.1111` pada Recall kelas `Rendah` (`0.9213` vs `0.8102`).
2. **Model Tanpa Histori (Cold-Start):** `LogisticRegression (B_Iklim_Region)` mencatat `Macro-F1 = 0.7131` dan `Recall Rendah = 0.9259`, meningkat konsisten dari 2021 ke 2023. Layak dipertimbangkan sebagai model pembanding jika tidak tersedia data produktivitas tahun sebelumnya.
3. **Keterbatasan yang Teridentifikasi:** Pada tahun yang stabil (seperti 2023), aturan sederhana `Persistence_Lag1` (`0.8929`) masih sangat sulit dikalahkan. Model boosting (`GradientBoosting`) cenderung kalah dari model yang lebih ter-regularisasi karena ukuran sampel latih masih kecil.
4. **Artefak Terkait:** `reports/cv_summary.csv`, `reports/cv_fold_details.csv`, `reports/cv_config.json`, `reports/figures/03_cv_macro_f1_comparison.png`.