# Data Dictionary: `dataset_padi_iklim_2019_2024.csv`

Dokumen ini mendefinisikan seluruh 19 kolom pada dataset final `data/processed/dataset_padi_iklim_2019_2024.csv` (`212` baris valid, unit observasi: 1 provinsi per 1 tahun).

## Daftar Kolom & Peran di Machine Learning

| No | Nama Kolom | Tipe Data | Satuan / Format | Peran di ML | Sumber | Keterangan & Aturan Validasi |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `nama_provinsi` | string | Teks kapital baku | Identifier | BPS | Nama resmi 38 provinsi Indonesia (baris agregat `INDONESIA` dibuang). |
| 2 | `luas_panen_ha` | float | hektare (ha) | **Dilarang jadi fitur** | BPS | Disimpan hanya untuk audit. Baru diketahui setelah panen (risiko *target leakage*). |
| 3 | `produktivitas_ku_ha` | float | kuintal/ha | **Sumber label (Audit)** | BPS | Nilai kontinu asli produktivitas padi (`1 ku/ha = 100 kg/ha`). Dilarang jadi fitur. |
| 4 | `produksi_ton` | float | ton (GKG) | **Dilarang jadi fitur** | BPS | Disimpan hanya untuk audit karena membentuk produktivitas secara langsung. |
| 5 | `tahun` | int | YYYY (2019-2024) | Kunci Split Waktu | BPS | Dipakai untuk *chronological split* (2019-2023 Train/Val, 2024 Test Set). |
| 6 | `kode_provinsi` | string | Kode 2 digit BPS | Identifier (Primary Key) | Mapping BPS | Kunci penggabungan utama bersama `tahun` (unik 100%, 0 duplikasi). |
| 7 | `pulau_region` | string | 6 kategori pulau | Fitur Konteks | Mapping | `Sumatera`, `Jawa`, `Bali_Nusa`, `Kalimantan`, `Sulawesi`, `Maluku_Papua`. |
| 8 | `lat` | float | Derajat lintang | Metadata Spasial | Mapping | Koordinat lintang titik sentra padi provinsi untuk penarikan NASA POWER. |
| 9 | `lon` | float | Derajat bujur | Metadata Spasial | Mapping | Koordinat bujur titik sentra padi provinsi untuk penarikan NASA POWER. |
| 10 | `titik_sentra` | string | Nama kabupaten/area | Metadata Spasial | Mapping | Kabupaten sentra padi rujukan per provinsi. |
| 11 | `lag1_produktivitas_ku_ha` | float | kuintal/ha | Fitur Historis (Opsional) | Turunan BPS | Produktivitas provinsi yang sama pada tahun `t-1`. Kosong (`NaN`) pada 2019 (34 baris) dan 5 baris 2023 akibat pemekaran Papua. |
| 12 | `kelas_produktivitas` | string | 3 kelas | **Target (`y`)** | Turunan BPS | `Rendah` (`< 40`), `Sedang` (`40 - 50`), `Tinggi` (`> 50 ku/ha`). |
| 13 | `curah_hujan_total_mm` | float | mm/tahun | Fitur Iklim | NASA POWER | Total akumulasi presipitasi bulanan (`PRECTOTCORR * jumlah_hari`) selama 12 bulan. |
| 14 | `curah_hujan_std_bulanan` | float | mm | Fitur Iklim | NASA POWER | Simpangan baku curah hujan antar-bulan (mengukur variasi musiman). |
| 15 | `jumlah_bulan_kering` | int | bulan (0-12) | Fitur Iklim | NASA POWER | Jumlah bulan dalam setahun dengan total curah hujan `< 60 mm`. |
| 16 | `suhu_rata2_c` | float | C | Fitur Iklim | NASA POWER | Rata-rata suhu permukaan 2 meter (`T2M`) sepanjang tahun. |
| 17 | `suhu_maks_rata2_c` | float | C | Fitur Iklim | NASA POWER | Rata-rata suhu maksimum bulanan (`T2M_MAX`) sepanjang tahun. |
| 18 | `kelembapan_rata2_pct` | float | % | Fitur Iklim | NASA POWER | Rata-rata kelembapan relatif (`RH2M`) sepanjang tahun. |
| 19 | `radiasi_matahari_mj` | float | MJ/m2/hari | Fitur Iklim | NASA POWER | Rata-rata radiasi surya permukaan (`ALLSKY_SFC_SW_DWN`). |

## Aturan Anti-Leakage yang Wajib Ditaati
1. Kolom `luas_panen_ha`, `produksi_ton`, dan `produktivitas_ku_ha` tidak boleh masuk ke matriks fitur `X`.
2. Seluruh transformasi statistik (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) berada di dalam `Pipeline` scikit-learn dan hanya di-`fit` pada *training fold*.
3. Data tahun `2024` hanya dipakai 1 kali pada evaluasi final (`src/models/evaluate_test.py`).