# Klasifikasi Tingkat Produktivitas Panen Padi di Indonesia (2019-2024)

Proyek Machine Learning tabular end-to-end untuk mengklasifikasikan tingkat produktivitas panen padi per provinsi di Indonesia (`Rendah`, `Sedang`, `Tinggi`) berdasarkan data pertanian resmi **Badan Pusat Statistik (BPS)** (era metode KSA) dan data agro-iklim terbuka **NASA POWER**.

Proyek ini dirancang secara bertahap dengan disiplin **anti-data leakage**, validasi berbasis urutan waktu (*chronological split*), perbandingan jujur terhadap baseline sederhana, dokumentasi lengkap per fase, dan alur kerja yang dapat direproduksi ulang.

---

## 1. Gambaran Umum Proyek

* **Rumusan Masalah:** Memetakan profil tingkat produktivitas padi per provinsi (`kuintal/hektare`, bukan total tonase agar tidak bias luas wilayah) sebagai alat bantu skrining dini terhadap daerah berisiko produktivitas rendah.
* **Jenis Tugas ML:** Multi-class Tabular Classification (`3` kelas).
* **Definisi Target (`kelas_produktivitas`):**
  * `Rendah`: `< 40.0 ku/ha`
  * `Sedang`: `40.0 - 50.0 ku/ha`
  * `Tinggi`: `> 50.0 ku/ha`
* **Unit Observasi:** `1` provinsi pada `1` tahun (`kode_provinsi`, `tahun`).
* **Cakupan Data Final:** `212` baris valid x `19` kolom (`34` provinsi pada 2019-2022, `38` provinsi pada 2023-2024).
* **Metrik Evaluasi Utama:** `Macro-F1 Score` dan `Recall kelas Rendah` (tidak bergantung pada `Accuracy` semata).

---

## 2. Alur Kerja Pipeline End-to-End

```text
[6 CSV Mentah BPS 2019-2024 di data/raw/]
                  |
                  v
    1. src/data/clean_bps.py
       - Hapus header bertingkat & baris agregat INDONESIA
       - Petakan 38 provinsi ke kode BPS, pulau_region, & koordinat sentra padi
       - Buat fitur historis lag1_produktivitas_ku_ha (dengan proteksi pemekaran Papua 2023)
       - Bentuk target 3 kelas (Rendah / Sedang / Tinggi)
                  |
                  v
    2. src/data/fetch_climate.py
       - Tarik data iklim bulanan (2019-2024) dari NASA POWER Agroclimatology API
       - Agregasi 7 fitur iklim tahunan per provinsi
       - Gabungkan ke data BPS menggunakan kunci (kode_provinsi, tahun) -> 212 baris x 19 kolom
                  |
                  v
    3. src/data/audit_eda.py
       - Cek integritas, duplikasi, missing value, & kewajaran fisik fitur iklim
       - Kunci tahun 2024 sebagai Test Set (EDA target hanya pada 2019-2023)
       - Hasilkan 2 grafik analitis di reports/figures/
                  |
                  v
    4. src/models/train_cv.py
       - Expanding Window CV (Val 2021, 2022, 2023) dengan Pipeline anti-leakage
       - Adu 2 Baseline vs 3 Kandidat Model pada 3 Skenario Fitur (A, B, C)
       - Simpan ringkasan CV, konfigurasi seed, dan grafik perbandingan
                  |
                  v
    5. src/models/evaluate_test.py
       - Latih ulang model terpilih pada seluruh data latih 2019-2023
       - Uji 1 kali pada Locked Test Set 2024 (n = 38 provinsi)
       - Hasilkan Confusion Matrix, Error Analysis, Subgroup Analysis, Permutation Importance
       - Simpan artefak model (.joblib) & metadata versi di artifacts/
```

---

## 3. Rincian Lengkap Pengerjaan per Fase

### Ringkasan Status Fase

| Fase | Nama Tahap | Script / Deliverable Utama | Status |
| :--- | :--- | :--- | :--- |
| **Fase 0** | Setup Proyek & Environment | Repo Git, `.gitignore`, `.venv`, `requirements.txt`, struktur folder | Selesai |
| **Fase 1** | Problem Framing & Use Case | Use Case Canvas, definisi target produktivitas & metrik utama | Selesai |
| **Fase 2** | Akuisisi & Integrasi Data | `clean_bps.py`, `fetch_climate.py`, `dataset_padi_iklim_2019_2024.csv` | Selesai |
| **Fase 3** | Data Audit, EDA & Dokumentasi | `audit_eda.py`, 2 grafik EDA, `DATASET_CARD.md`, `DATA_DICTIONARY.md` | Selesai |
| **Fase 4-5** | Split Kronologis, Baseline & CV | `train_cv.py`, Expanding Window CV (2019-2023), `EXPERIMENT_LOG.md` | Selesai |
| **Fase 6** | Evaluasi Final 2024 & Packaging | `evaluate_test.py`, artefak `.joblib`, error analysis, `model_card.md` | Selesai |
| **Fase 7** | Inferensi & Antarmuka (Opsional) | `src/inference/predict.py` atau dashboard interaktif | Rencana Opsional |

---

### Fase 0: Setup Proyek & Environment
* **Tujuan:** Membangun pondasi repositori Git dan lingkungan Python yang terisolasi agar proyek rapi dan mudah dijalankan di komputer lain.
* **Aktivitas:**
  * Membuat struktur folder terpisah (`data/raw`, `data/processed`, `docs`, `reports/figures`, `src/data`, `src/models`, `src/inference`, `artifacts`).
  * Mengonfigurasi `.gitignore` agar `.venv/`, `__pycache__/`, dan file cache tidak masuk ke Git.
  * Menginstal library inti Python (`pandas`, `numpy`, `requests`, `scikit-learn`, `matplotlib`, `seaborn`) dan mencatatnya di `requirements.txt`.
* **Deliverable:** Struktur repo standar, `.gitignore`, `requirements.txt`.

### Fase 1: Problem Framing & Perancangan Eksperimen
* **Tujuan:** Mengunci masalah yang tepat sebelum memilih algoritma.
* **Keputusan Teknis Utama:**
  * Memilih **produktivitas (`ku/ha`)** alih-alih total produksi (`ton`) agar model tidak sekadar menghafal provinsi berlahan luas.
  * Melarang kolom pasca-panen (`luas_panen_ha`, `produksi_ton`, `produktivitas_ku_ha`) masuk sebagai fitur prediktor untuk mencegah *target leakage*.
  * Menetapkan metrik `Macro-F1` dan `Recall kelas Rendah` sejak awal sebelum melihat hasil eksperimen.
  * Menetapkan dua baseline wajib: `Dummy_Majority` dan `Persistence_Lag1` (aturan tebak kelas tahun ini sama dengan tahun lalu).

### Fase 2: Akuisisi Data & Pipeline Integrasi
* **Tujuan:** Menggabungkan data resmi pertanian BPS dengan data iklim terbuka secara terstruktur dan dapat diulang.
* **Sumber Data:**
  1. **BPS (`data/raw/`):** 6 file CSV *Luas Panen, Produksi, dan Produktivitas Padi Menurut Provinsi* tahun `2019` sampai `2024` (era metode KSA).
  2. **NASA POWER API:** Data agro-iklim bulanan (`PRECTOTCORR`, `T2M`, `T2M_MAX`, `RH2M`, `ALLSKY_SFC_SW_DWN`) pada titik koordinat sentra padi masing-masing 38 provinsi.
* **Aktivitas & Penanganan Data (`src/data/clean_bps.py` & `src/data/fetch_climate.py`):**
  * Menghapus 4 baris header bertingkat, baris total `INDONESIA`, dan 16 baris tanda `-` (4 provinsi pemekaran Papua pada 2019-2022 yang saat itu belum berdiri).
  * Memverifikasi konsistensi rumus BPS `(produksi_ton * 10) / luas_panen_ha` terhadap kolom produktivitas (selisih maksimum hanya `0.0049 ku/ha`, murni pembulatan).
  * Membuat fitur `lag1_produktivitas_ku_ha` dengan proteksi *structural break* pemekaran wilayah Papua pada 2023 (luas panen Papua turun dari ~50 ribu ha menjadi ~840 ha karena Merauke masuk Papua Selatan, sehingga `lag1` Papua 2023 sengaja dikosongkan).
  * Mengagregasi 7 fitur iklim tahunan (`curah_hujan_total_mm`, `curah_hujan_std_bulanan`, `jumlah_bulan_kering` `< 60 mm`, `suhu_rata2_c`, `suhu_maks_rata2_c`, `kelembapan_rata2_pct`, `radiasi_matahari_mj`) untuk 38/38 provinsi dengan `0` *missing value*.
* **Deliverable:** `province_coords.csv`, `bps_padi_clean_2019_2024.csv`, `climate_nasa_power_2019_2024.csv`, dan dataset utama `dataset_padi_iklim_2019_2024.csv` (`212` baris x `19` kolom).

### Fase 3: Data Audit, EDA & Dokumentasi Dataset
* **Tujuan:** Memverifikasi kualitas dataset gabungan dan memahami pola fitur vs target tanpa menyentuh Test Set 2024.
* **Temuan Terverifikasi (`src/data/audit_eda.py`):**
  * **Integritas:** `0` duplikasi `(kode_provinsi, tahun)`, seluruh fitur iklim berada dalam rentang fisik wajar Indonesia (suhu rata-rata `13.90` sampai `28.93 C`, curah hujan total `975.32` sampai `4811.87 mm/tahun`, kelembapan `72.52%` sampai `91.98%`).
  * **Missing Value Sah:** `39` baris kosong hanya pada `lag1_produktivitas_ku_ha` (`34` baris tahun 2019 + `5` baris tahun 2023 akibat pemekaran Papua). Tahun 2024 memiliki `0` missing value.
  * **Split Kronologis:** `174` baris Train/Validation (`2019-2023`) dan `38` baris Locked Test Set (`2024`).
  * **Stabilitas Antar-Tahun:** Korelasi Spearman `lag1_produktivitas_ku_ha` terhadap produktivitas tahun berjalan sangat kuat (`0.933`).
  * **Regional Confounding:** Korelasi fitur iklim (`jumlah_bulan_kering` `+0.350`, `kelembapan_rata2_pct` `-0.308`, `curah_hujan_total_mm` `-0.282`) dipengaruhi kuat oleh karakter wilayah (Jawa dan Bali/Nusa dominan kelas `Tinggi` dengan iklim monsunal dan irigasi teknis, sedangkan Kalimantan dominan kelas `Rendah` dengan curah hujan tinggi sepanjang tahun). Korelasi ini tidak boleh ditafsirkan sebagai hubungan sebab-akibat langsung.
* **Deliverable:** `src/data/audit_eda.py`, `docs/DATASET_CARD.md`, `docs/DATA_DICTIONARY.md`, `reports/figures/01_climate_by_class_train.png`, `reports/figures/02_correlation_heatmap_train.png`.

### Fase 4-5: Split Kronologis, Pipeline Anti-Leakage, Baseline & Validasi CV
* **Tujuan:** Membandingkan baseline dan kandidat model secara adil pada data `2019-2023` tanpa mengintip data `2024`.
* **Desain Eksperimen (`src/models/train_cv.py`, `random_seed = 42`):**
  * **Skema Validasi:** Expanding Window CV dengan 3 fold:
    * Fold 1: Train `2019-2020` -> Val `2021` (`34` baris)
    * Fold 2: Train `2019-2021` -> Val `2022` (`34` baris)
    * Fold 3: Train `2019-2022` -> Val `2023` (`38` baris)
  * **Anti-Leakage Pipeline:** `SimpleImputer`, `StandardScaler`, dan `OneHotEncoder` dibungkus dalam `ColumnTransformer` + `Pipeline` dan hanya di-`fit` pada masing-masing *training fold*.
  * **3 Skenario Fitur:** `A_Iklim_Saja` (7 fitur iklim), `B_Iklim_Region` (+ `pulau_region`), dan `C_Iklim_Region_Lag1` (+ `lag1_produktivitas_ku_ha`).
  * **Kandidat Model:** `LogisticRegression`, `RandomForestClassifier`, dan `GradientBoostingClassifier` dibandingkan terhadap `Dummy_Majority` dan `Persistence_Lag1`.
* **Hasil Ringkas Validasi CV (Rata-rata 3 Fold: 2021, 2022, 2023):**

| Skenario | Model | Macro-F1 (Mean) | Macro-F1 (Std) | Recall Rendah | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `C_Iklim_Region_Lag1` | `RandomForest` | **0.7658** | **0.0349** | 0.9213 | **0.7848** |
| `C_Iklim_Region_Lag1` | `LogisticRegression` | 0.7634 | 0.0599 | 0.8102 | 0.7740 |
| `Baseline` | `Persistence_Lag1` | 0.7555 | 0.1512 | 0.8102 | 0.7590 |
| `B_Iklim_Region` | `LogisticRegression` | 0.7131 | 0.0589 | **0.9259** | 0.7152 |
| `A_Iklim_Saja` | `RandomForest` | 0.5984 | 0.0155 | 0.8380 | 0.6037 |
| `Baseline` | `Dummy_Majority` | 0.1735 | 0.0288 | 0.0000 | 0.3550 |

* **Keputusan Seleksi Model untuk Fase 6:**
  * **Model Utama:** `RandomForest (C_Iklim_Region_Lag1)` dipilih karena memiliki Macro-F1 tertinggi, variasi lintas tahun paling stabil (`std 0.0349` vs `0.1512` pada `Persistence_Lag1`), dan Recall kelas `Rendah` `0.9213`.
  * **Model Pembanding Cold-Start:** `LogisticRegression (B_Iklim_Region)` dipilih untuk skenario prediksi tanpa data histori panen tahun lalu.
* **Deliverable:** `src/models/train_cv.py`, `docs/EXPERIMENT_LOG.md`, `reports/cv_summary.csv`, `reports/cv_fold_details.csv`, `reports/cv_config.json`, `reports/figures/03_cv_macro_f1_comparison.png`.

### Fase 6: Evaluasi Final (Locked Test Set 2024), Error Analysis & Packaging
* **Tujuan:** Mengukur generalisasi akhir pada tahun `2024` (`n = 38` provinsi) yang belum pernah disentuh, membedah pola kesalahan, mengukur kontribusi fitur, dan menyimpan artefak model siap pakai.
* **Hasil Evaluasi Final (`src/models/evaluate_test.py`):**

| Skenario | Model | n_train | Macro-F1 | Recall Rendah | Recall Sedang | Recall Tinggi | Accuracy | Log Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C_Iklim_Region_Lag1` | `RandomForest (Utama)` | 135 | 0.8116 | **1.0000** | 0.5625 | **1.0000** | 0.8158 | 0.5222 |
| `B_Iklim_Region` | `LogisticRegression (Cold-Start)` | 174 | 0.7094 | **1.0000** | 0.4375 | 0.8462 | 0.7105 | 0.7088 |
| `Baseline` | `Persistence_Lag1` | 174 | **0.9244** | 0.8889 | **0.9375** | 0.9231 | **0.9211** | - |
| `Baseline` | `Dummy_Majority` | 174 | 0.1975 | 0.0000 | 1.0000 | 0.0000 | 0.4211 | - |

* **Analisis Kesalahan & Interpretasi Jujur:**
  * **Pola Error (`7` salah dari `38` provinsi pada `RandomForest`):** Seluruh `7` kesalahan terjadi pada provinsi berkategori aktual `Sedang` yang berada dekat ambang batas (`40` atau `50 ku/ha`): `4` provinsi diprediksi `Rendah` (Kep. Bangka Belitung, Kalimantan Selatan, Papua, Papua Selatan) dan `3` provinsi diprediksi `Tinggi` (Bengkulu, DKI Jakarta, DI Yogyakarta). Penyebabnya adalah efek `class_weight="balanced"` yang memaksimalkan Recall kelas `Rendah` (`100%`) dan `Tinggi` (`100%`), namun mempersempit margin kelas `Sedang`.
  * **Nilai Tambah vs Baseline:** Pada 2024 yang stabil, aturan `Persistence_Lag1` unggul secara agregat (`Macro-F1 0.9244`, `35/38` benar). Namun `RandomForest` tetap unggul dalam deteksi dini wilayah produktivitas `Rendah` (`9/9` atau `100%`, dibanding `8/9` pada `Persistence_Lag1`) dan jauh lebih konsisten lintas tahun pada CV.
  * **Permutation Importance (Model Utama pada 2024, scoring Macro-F1):** Fitur paling dominan adalah `lag1_produktivitas_ku_ha` (`0.2462 ± 0.0689`), disusul sinyal iklim dari `curah_hujan_total_mm` (`0.0259 ± 0.0069`), `suhu_rata2_c` (`0.0226`), dan `suhu_maks_rata2_c` (`0.0206`).
* **Deliverable:** `src/models/evaluate_test.py`, `artifacts/rf_padi_iklim_lag1_v1.joblib`, `artifacts/lr_padi_iklim_region_v1.joblib`, `artifacts/model_metadata.json`, `reports/model_card.md`, `reports/test_2024_*.csv`, `reports/figures/04_confusion_matrix_test_2024.png`, `reports/figures/05_feature_importance_test_2024.png`.

### Fase 7 (Rencana Opsional): Inferensi & Pengembangan v2
* Membuat script inferensi mandiri (`src/inference/predict.py`) atau prototipe dashboard Streamlit untuk simulasi prediksi input iklim dan histori baru.
* Arah pengembangan v2 untuk mengatasi keterbatasan sampel level provinsi: menurunkan granularitas ke level **Kabupaten/Kota**, menambahkan fitur anomali iklim (selisih terhadap normal historis wilayah), dan menguji pendekatan regresi atau prediksi perubahan tahunan ($\Delta y_t = y_t - y_{t-1}$).

---

## 4. Struktur Folder Repositori

```text
MESIN-LEARNING-ANGGREK-MEKAR/
├── .gitignore
├── README.md
├── requirements.txt
├── artifacts/
│   ├── rf_padi_iklim_lag1_v1.joblib         # Model utama (RandomForest C)
│   ├── lr_padi_iklim_region_v1.joblib       # Model cold-start (LogisticRegression B)
│   └── model_metadata.json                  # Metadata versi, fitur, seed, & metrik final
├── data/
│   ├── raw/                                 # 6 file CSV asli BPS (2019-2024)
│   └── processed/
│       ├── province_coords.csv              # Koordinat titik sentra padi 38 provinsi
│       ├── bps_padi_clean_2019_2024.csv     # Data BPS bersih + lag-1 + label
│       ├── climate_nasa_power_2019_2024.csv # Data iklim tahunan NASA POWER
│       └── dataset_padi_iklim_2019_2024.csv # Dataset gabungan final (212 x 19)
├── docs/
│   ├── DATASET_CARD.md                      # Asal data, lisensi, & keterbatasan
│   ├── DATA_DICTIONARY.md                   # Definisi seluruh 19 kolom & aturan anti-leakage
│   └── EXPERIMENT_LOG.md                    # Log lengkap Expanding Window CV (2019-2023)
├── reports/
│   ├── cv_config.json                       # Konfigurasi eksperimen CV
│   ├── cv_fold_details.csv                  # Skor detail CV per fold (2021-2023)
│   ├── cv_summary.csv                       # Ringkasan skor CV antar model
│   ├── test_2024_metrics.csv                # Perbandingan metrik final 2024
│   ├── test_2024_predictions.csv            # Prediksi & probabilitas 38 provinsi 2024
│   ├── test_2024_errors.csv                 # Daftar 7 provinsi salah tebak pada 2024
│   ├── test_2024_subgroup_region.csv        # Evaluasi akurasi per region pada 2024
│   ├── test_2024_permutation_importance.csv # Permutation importance model utama
│   ├── model_card.md                        # Laporan lengkap evaluasi, risiko, & rekomendasi
│   └── figures/
│       ├── 01_climate_by_class_train.png
│       ├── 02_correlation_heatmap_train.png
│       ├── 03_cv_macro_f1_comparison.png
│       ├── 04_confusion_matrix_test_2024.png
│       └── 05_feature_importance_test_2024.png
└── src/
    ├── data/
    │   ├── clean_bps.py
    │   ├── fetch_climate.py
    │   └── audit_eda.py
    ├── models/
    │   ├── train_cv.py
    │   └── evaluate_test.py
    └── inference/                           # (Opsional Fase 7)
```

---

## 5. Cara Menjalankan Program (Panduan Kolaborator)

Folder `.venv` sengaja tidak diunggah ke GitHub. Setelah menyalin proyek ini, ikuti langkah berikut di komputer lokal (minimal **Python 3.10+**):

### Langkah 1: Clone atau Ekstrak Proyek
```bash
git clone [https://github.com/Danzzpo/MESIN-LEARNING-ANGGREK-MEKAR.git](https://github.com/Danzzpo/MESIN-LEARNING-ANGGREK-MEKAR.git)
cd MESIN-LEARNING-ANGGREK-MEKAR
```
*(Jika mengunduh ZIP dari GitHub, ekstrak dulu lalu buka folder hasil ekstrak di VS Code dan buka terminal.)*

### Langkah 2: Buat & Aktifkan Virtual Environment
```bash
python -m venv .venv
```

Aktifkan `.venv` sesuai terminal yang digunakan:
* **Windows (Git Bash):** `source .venv/Scripts/activate`
* **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
* **Windows (CMD):** `.venv\Scripts\activate.bat`
* **macOS / Linux:** `source .venv/bin/activate`

Pastikan tanda `(.venv)` muncul di awal baris terminal sebelum melanjutkan.

### Langkah 3: Install Library
```bash
pip install -r requirements.txt
```

### Langkah 4: Jalankan Pipeline

**Opsi A - Jalur Cepat (Offline, langsung memakai `data/processed/dataset_padi_iklim_2019_2024.csv`):**
```bash
python src/data/audit_eda.py
python src/models/train_cv.py
python src/models/evaluate_test.py
```

**Opsi B - Jalur Penuh dari Nol (membutuhkan internet untuk menarik ulang iklim dari NASA POWER API):**
```bash
python src/data/clean_bps.py
python src/data/fetch_climate.py
python src/data/audit_eda.py
python src/models/train_cv.py
python src/models/evaluate_test.py
```

### Verifikasi Output Berhasil
* `audit_eda.py` mencetak `212 baris x 19 kolom` dan menyimpan 2 grafik EDA di `reports/figures/`.
* `train_cv.py` mencetak tabel CV 2019-2023 dengan `RandomForest (C_Iklim_Region_Lag1)` di `Macro-F1 = 0.7658`.
* `evaluate_test.py` mencetak evaluasi final Test Set 2024 (`RandomForest` `Macro-F1 = 0.8116`, `Recall Rendah = 1.0000`) serta memperbarui artefak `.joblib` di `artifacts/` dan laporan di `reports/`.

---

## 6. Troubleshooting Umum

| Kendala | Solusi Cepat |
| :--- | :--- |
| PowerShell menolak aktivasi `.venv` (`running scripts is disabled`) | Jalankan `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` lalu coba aktifkan ulang, atau gunakan terminal **Git Bash** / **CMD**. |
| `pip install -r requirements.txt` gagal karena beda versi Python atau OS | Install paket inti langsung tanpa versi kaku: `pip install pandas numpy requests scikit-learn matplotlib seaborn joblib` |
| Muncul `ModuleNotFoundError` saat menjalankan script | Pastikan `(.venv)` aktif di terminal, atau jalankan eksplisit lewat `.venv/Scripts/python.exe src/models/evaluate_test.py`. |

---

## 7. Konvensi Commit Git & Referensi Dokumen

Riwayat pengembangan di repositori ini mengikuti pola commit per fase:
* `chore(phase-0):` inisialisasi repo, `.gitignore`, dan `requirements.txt`
* `feat(phase-2):` pipeline pembersihan data BPS dan akuisisi iklim NASA POWER
* `docs(phase-3):` audit data, grafik EDA, `DATASET_CARD.md`, dan `DATA_DICTIONARY.md`
* `feat(phase-4-5):` validasi kronologis CV, perbandingan baseline vs model, dan `EXPERIMENT_LOG.md`
* `eval(phase-6):` evaluasi final Test Set 2024, error analysis, `model_card.md`, dan ekspor `.joblib`

Dokumen pendukung lengkap:
* [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)
* [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md)
* [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)
* [`reports/model_card.md`](reports/model_card.md)
