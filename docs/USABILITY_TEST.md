# Laporan Uji Orang Awam (Usability Testing MVP)

## 1. Tujuan & Metode Pengujian
* **Aplikasi yang Diuji:** MVP Streamlit (`app.py`) Klasifikasi Produktivitas Padi Indonesia
* **Tanggal Pengujian:** [Isi tanggal, mis. 18 Desember 2026]
* **Jumlah Responden:** [3 - 5 orang non-ML di luar tim]
* **Skenario Tugas yang Diminta ke Responden:**
  1. Pilih 1 provinsi asal atau provinsi yang dikenal pada tahun 2024, lalu baca kelas prediksinya.
  2. Ubah parameter cuaca (misalnya naikkan `Jumlah Bulan Kering` atau turunkan `Curah Hujan Total`) untuk melihat apakah probabilitas berubah.
  3. Aktifkan `Mode Cold-Start` dan jelaskan perbedaannya menurut pemahaman responden.

## 2. Profil Singkat Responden & Ringkasan Hasil

| No | Inisial / Latar Belakang | Tugas 1 (Berhasil?) | Tugas 2 (Berhasil?) | Tugas 3 (Berhasil?) | Pemahaman Istilah (1-5) | Kendala / Kebingungan Utama |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | [Contoh: R1 - Mahasiswa Manajemen] | Ya | Ya | Perlu dibantu | 4 | Awalnya tidak tahu arti satuan `ku/ha` dan istilah `Cold-Start`. |
| 2 | [Isi data responden 2] | | | | | |
| 3 | [Isi data responden 3] | | | | | |

## 3. Temuan Utama & Perbaikan yang Diterapkan ke MVP
* **Temuan 1:** [Contoh: Responden bingung arti `ku/ha` dan `Lag-1`.]
  * **Aksi Perbaikan di `app.py`:** [Contoh: Menambahkan teks penjelasan singkat "1 ku/ha = 100 kg/ha" dan mengganti label teknis menjadi bahasa sehari-hari.]
* **Temuan 2:** [Isi temuan nyata kedua dari responden.]
  * **Aksi Perbaikan di `app.py`:** [Isi perubahan nyata yang di-commit ke `app.py`.]

## 4. Kesimpulan Kelayakan Pameran
[Ringkas 2-3 kalimat apakah pengunjung awam di pameran UAS sudah bisa memahami tujuan aplikasi, hasil prediksi, dan batasan model secara mandiri.]