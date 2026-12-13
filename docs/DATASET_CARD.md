# Dataset Card: Produktivitas Padi & Agro-Iklim Indonesia (2019-2024)

## 1. Ringkasan Dataset
* **Nama Dataset:** Dataset Gabungan Produktivitas Padi BPS & Agro-Iklim NASA POWER Indonesia (2019-2024)
* **File Utama:** `data/processed/dataset_padi_iklim_2019_2024.csv`
* **Unit Observasi:** 1 Provinsi pada 1 Tahun (`kode_provinsi`, `tahun`)
* **Jumlah Baris Valid:** 212 baris (34 provinsi pada 2019-2022, 38 provinsi pada 2023-2024)
* **Jumlah Kolom:** 19 kolom

## 2. Sumber Data & Lisensi
1. **Data Pertanian (Target & Histori):**
   * **Penerbit:** Badan Pusat Statistik (BPS) Republik Indonesia (`bps.go.id`)
   * **Tabel:** *Luas Panen, Produksi, dan Produktivitas Padi Menurut Provinsi* (2019-2024, era metode KSA)
   * **File Mentah:** 6 file CSV di `data/raw/`
   * **Ketentuan Penggunaan:** Data statistik publik pemerintah; digunakan untuk tujuan riset dan pembelajaran dengan mencantumkan atribusi sumber BPS. *(Status rincian klausul lisensi portal & status ATAP/ASEM tahun 2024: perlu dicatat sesuai catatan kaki publikasi BPS saat unduh.)*
2. **Data Iklim (Fitur Prediktor):**
   * **Penerbit:** NASA Langley Research Center (LaRC) POWER Project (*Agroclimatology Community*, endpoint `temporal/monthly/point`)
   * **Parameter:** `PRECTOTCORR`, `T2M`, `T2M_MAX`, `RH2M`, `ALLSKY_SFC_SW_DWN`
   * **Ketentuan Penggunaan:** Data publik terbuka NASA untuk penggunaan riset/edukasi dengan atribusi sumber NASA POWER.
3. **Privasi & Etika:** Seluruh data bersifat agregat wilayah tingkat provinsi dan tidak memuat data pribadi individu (PII).

## 3. Prosedur Pembersihan & Pelabelan
* **Pembersihan BPS (`src/data/clean_bps.py`):** Menghapus 4 baris header bertingkat dan baris total `INDONESIA`. Sebanyak 16 baris bernilai `-` pada 4 provinsi pemekaran Papua (2019-2022) dihapus karena wilayah administratif tersebut belum berdiri pada periode itu.
* **Proteksi Structural Break:** Pada 2023, luas panen Provinsi Papua turun drastis dari ~50 ribu ha menjadi ~840 ha karena sentra padi Merauke masuk ke Provinsi Papua Selatan. Untuk mencegah sinyal keliru, `lag1_produktivitas_ku_ha` Provinsi Papua tahun 2023 sengaja dikosongkan (`NaN`).
* **Definisi Target (`kelas_produktivitas`):** Ambang batas tetap berbasis kuintal per hektare:
  * `Rendah`: `< 40.0 ku/ha`
  * `Sedang`: `40.0 - 50.0 ku/ha`
  * `Tinggi`: `> 50.0 ku/ha`

## 4. Keterbatasan & Potensi Bias
1. **Ukuran Sampel Kecil:** Hanya 212 baris total (174 Train/Val, 38 Test). Model kompleks sangat rentan *overfitting* sehingga wajib memakai validasi kronologis dan regularisasi ketat.
2. **Penyederhanaan Spasial Iklim:** Iklim satu provinsi diwakili oleh satu titik koordinat sentra padi utama (`province_coords.csv`). Untuk provinsi luas dengan topografi beragam, satu titik belum menangkap variasi cuaca mikro seluruh kabupaten.
3. **Asumsi Waktu Prediksi (*Nowcast/Hindcast*):** Fitur iklim diagregasi dari bulan Januari sampai Desember pada tahun panen yang sama. Untuk sistem peringatan dini pra-panen di dunia nyata, agregasi iklim perlu dibatasi hanya pada bulan musim tanam sebelum panen raya.
4. **Regional Confounding:** Perbedaan kelas produktivitas antar-provinsi sangat dipengaruhi oleh faktor non-iklim yang belum ada di dataset (infrastruktur irigasi, kesuburan tanah vulkanis vs rawa gambut, akses pupuk, dan varietas benih). Korelasi fitur iklim tidak boleh ditafsirkan sebagai hubungan sebab-akibat langsung.
5. **Sensitivitas Provinsi Berlahan Sangat Kecil:** Beberapa provinsi seperti Papua Pegunungan (`9.66 ha` di 2024) dan Kep. Riau (`113.33 ha` di 2024) memiliki luas panen sangat kecil sehingga angka produktivitas per hektarenya lebih fluktuatif.