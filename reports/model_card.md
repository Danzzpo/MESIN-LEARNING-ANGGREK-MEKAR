# Model Card: Klasifikasi Tingkat Produktivitas Panen Padi Indonesia (v1)

## 1. Ringkasan Model
* **Nama Proyek:** Klasifikasi Tingkat Produktivitas Panen Padi di Indonesia (2019-2024)
* **Artefak Model Tersimpan:**
  * Model Utama (dengan histori): `artifacts/rf_padi_iklim_lag1_v1.joblib` (`RandomForestClassifier`, skenario `C_Iklim_Region_Lag1`)
  * Model Cold-Start (tanpa histori): `artifacts/lr_padi_iklim_region_v1.joblib` (`LogisticRegression`, skenario `B_Iklim_Region`)
  * Metadata Konfigurasi: `artifacts/model_metadata.json`
* **Target Prediksi:** 3 kelas produktivitas padi (`Rendah` `< 40`, `Sedang` `40 - 50`, `Tinggi` `> 50 ku/ha`)
* **Unit Observasi:** 1 Provinsi per 1 Tahun
* **Data Pelatihan Final:** 2019-2023 (`135` baris valid ber-lag untuk Model Utama; `174` baris untuk Model Cold-Start)
* **Data Evaluasi Final (Locked Holdout):** Tahun `2024` (`38` provinsi, tidak digunakan selama tuning atau pemilihan model)

---

## 2. Tujuan Penggunaan & Batasan Operasional
* **Penggunaan yang Disarankan:** Alat bantu skrining awal (*early screening*) untuk memetakan provinsi berisiko mengalami produktivitas padi kategori `Rendah`, serta baseline eksperimen riset/akademik berbasis data publik BPS dan NASA POWER.
* **Penggunaan yang Tidak Disarankan:** Tidak layak dijadikan satu-satunya dasar keputusan alokasi anggaran, kebijakan impor, atau keputusan operasional berisiko tinggi tanpa verifikasi lapangan dan data level kabupaten/kota.

---

## 3. Hasil Evaluasi Final pada Test Set 2024 (n = 38 Provinsi)

| Skenario | Model | n_train | Macro-F1 | Weighted-F1 | Recall Rendah | Recall Sedang | Recall Tinggi | Accuracy | Log Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C_Iklim_Region_Lag1` | `RandomForest (Utama)` | 135 | 0.8116 | 0.8037 | **1.0000** | 0.5625 | **1.0000** | 0.8158 | 0.5222 |
| `B_Iklim_Region` | `LogisticRegression (Cold-Start)` | 174 | 0.7094 | 0.6899 | **1.0000** | 0.4375 | 0.8462 | 0.7105 | 0.7088 |
| `Baseline` | `Persistence_Lag1` | 174 | **0.9244** | **0.9215** | 0.8889 | **0.9375** | 0.9231 | **0.9211** | - |
| `Baseline` | `Dummy_Majority` | 174 | 0.1975 | 0.2495 | 0.0000 | 1.0000 | 0.0000 | 0.4211 | - |

### Classification Report Model Utama (`RandomForest C`) pada 2024
* **Rendah (`n=9`):** Precision `0.6923` | Recall `1.0000` | F1 `0.8182`
* **Sedang (`n=16`):** Precision `1.0000` | Recall `0.5625` | F1 `0.7200`
* **Tinggi (`n=13`):** Precision `0.8125` | Recall `1.0000` | F1 `0.8966`

---

## 4. Error Analysis & Performa per Subgroup (Region)

### Pola Kesalahan Model Utama (`7` salah dari `38` provinsi)
Seluruh `7` kesalahan terjadi pada provinsi berkategori aktual `Sedang` yang berada dekat batas ambang (`40 ku/ha` atau `50 ku/ha`):
* **Diprediksi `Rendah` (4 provinsi):** Kep. Bangka Belitung (`42.57`), Kalimantan Selatan (`41.83`), Papua (`43.14`), Papua Selatan (`46.17`).
* **Diprediksi `Tinggi` (3 provinsi):** Bengkulu (`48.92`), DKI Jakarta (`46.29`), DI Yogyakarta (`46.70`).

**Akar penyebab:** Penggunaan `class_weight="balanced"` menaikkan sensitivitas pada kelas `Rendah` dan `Tinggi` (keduanya mencapai Recall `100%`), namun mempersempit margin keputusan kelas `Sedang` di area perbatasan dan menarik prediksi ke kelas mayoritas region masing-masing.

### Performa per Subgroup (`pulau_region`) pada 2024

| Region | Jumlah Provinsi | Benar (RF Utama) | Accuracy RF | Benar (Persistence) | Accuracy Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Jawa | 6 | 4 | 0.6667 | 5 | 0.8333 |
| Maluku_Papua | 8 | 6 | 0.7500 | 7 | 0.8750 |
| Kalimantan | 5 | 4 | 0.8000 | 5 | 1.0000 |
| Sumatera | 10 | 8 | 0.8000 | 10 | 1.0000 |
| Bali_Nusa | 3 | 3 | 1.0000 | 3 | 1.0000 |
| Sulawesi | 6 | 6 | 1.0000 | 5 | 0.8333 |

---

## 5. Interpretabilitas Fitur (Permutation Importance, Scoring = Macro-F1)

| Fitur | Importance Mean | Importance Std | Interpretasi |
| :--- | :---: | :---: | :--- |
| `lag1_produktivitas_ku_ha` | 0.2462 | 0.0689 | Prediktor dominan karena produktivitas provinsi stabil antar-tahun. |
| `curah_hujan_total_mm` | 0.0259 | 0.0069 | Fitur iklim paling konsisten memberikan sinyal tambahan pada 2024. |
| `suhu_rata2_c` | 0.0226 | 0.0409 | Berkontribusi positif namun variasi antar-pengulangan cukup tinggi. |
| `suhu_maks_rata2_c` | 0.0206 | 0.0307 | Menangkap variasi suhu maksimum dengan ketidakpastian moderat. |
| `pulau_region` | 0.0041 | 0.0353 | Kontribusi marginal kecil setelah `lag1` dimasukkan. |
| `curah_hujan_std_bulanan` | 0.0009 | 0.0050 | Hampir tidak berdampak pada Test Set 2024. |
| `jumlah_bulan_kering` | 0.0000 | 0.0000 | Redundan setelah adanya curah hujan total dan histori `lag1`. |
| `radiasi_matahari_mj` | 0.0000 | 0.0000 | Tidak memberi penurunan Macro-F1 saat diacak pada 2024. |
| `kelembapan_rata2_pct` | 0.0000 | 0.0000 | Redundan dengan curah hujan total dan karakter region. |

---

## 6. Evaluasi Kritis & Rekomendasi Pengembangan v2
1. **Perbandingan Jujur dengan Baseline:** Pada tahun 2024 yang stabil, aturan sederhana `Persistence_Lag1` (`Macro-F1 0.9244`) mengungguli `RandomForest` (`0.8116`). Namun, `RandomForest` tetap unggul pada konsistensi lintas tahun di CV (`std 0.0349` vs `0.1512`) dan mencapai **Recall kelas `Rendah` 100%** pada 2024 (dibanding `88.89%` pada `Persistence_Lag1`).
2. **Keterbatasan Utama:** Sampel pelatihan masih kecil (level provinsi, 2019-2023), iklim diwakili satu titik sentra per provinsi, agregasi iklim bersifat tahun penuh (*nowcast*), dan faktor agronomi non-iklim (irigasi, jenis tanah, pupuk, benih) belum tersedia.
3. **Arah Perbaikan (Versi Berikutnya):**
   * Turunkan granularitas ke level **Kabupaten/Kota** untuk memperbesar jumlah sampel secara signifikan.
   * Uji **Regresi atau Prediksi Delta YoY** ($\Delta y_t = y_t - y_{t-1}$) menggunakan anomali iklim (selisih hujan/suhu terhadap normal historis wilayah) agar model benar-benar belajar dampak guncangan cuaca, bukan sekadar meniru `lag1`.
   * Evaluasi ulang bobot kelas (tanpa `balanced` berlebih atau dengan *threshold tuning* di CV) untuk menyeimbangkan *precision* `Rendah` dan *recall* `Sedang`.