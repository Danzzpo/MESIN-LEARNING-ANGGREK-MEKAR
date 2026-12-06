from pathlib import Path
import re
import numpy as np
import pandas as pd

# Pemetaan 38 provinsi: (kode_bps, nama_provinsi, region, lat, lon, keterangan_sentra)
PROVINCE_META = [
    ("11", "ACEH", "Sumatera", 5.18, 97.14, "Aceh Utara / Pidie"),
    ("12", "SUMATERA UTARA", "Sumatera", 3.55, 98.85, "Deli Serdang / Serdang Bedagai"),
    ("13", "SUMATERA BARAT", "Sumatera", -0.79, 100.66, "Solok / Tanah Datar"),
    ("14", "RIAU", "Sumatera", 0.33, 101.03, "Kampar / Indragiri Hilir"),
    ("15", "JAMBI", "Sumatera", -2.07, 101.40, "Kerinci / Tanjung Jabung Timur"),
    ("16", "SUMATERA SELATAN", "Sumatera", -2.85, 104.70, "Banyuasin / OKU Timur"),
    ("17", "BENGKULU", "Sumatera", -4.40, 102.92, "Bengkulu Selatan / Lebong"),
    ("18", "LAMPUNG", "Sumatera", -5.05, 105.35, "Lampung Tengah / Lampung Timur"),
    ("19", "KEP. BANGKA BELITUNG", "Sumatera", -2.97, 106.46, "Bangka Selatan"),
    ("21", "KEP. RIAU", "Sumatera", 1.05, 104.45, "Bintan / Lingga"),
    ("31", "DKI JAKARTA", "Jawa", -6.15, 106.94, "Jakarta Utara / Cakung"),
    ("32", "JAWA BARAT", "Jawa", -6.33, 108.32, "Indramayu / Karawang"),
    ("33", "JAWA TENGAH", "Jawa", -7.02, 110.92, "Grobogan / Cilacap"),
    ("34", "DI YOGYAKARTA", "Jawa", -7.75, 110.38, "Sleman / Bantul"),
    ("35", "JAWA TIMUR", "Jawa", -7.12, 112.42, "Lamongan / Ngawi"),
    ("36", "BANTEN", "Jawa", -6.31, 106.10, "Pandeglang / Lebak"),
    ("51", "BALI", "Bali_Nusa", -8.54, 115.12, "Tabanan / Gianyar"),
    ("52", "NUSA TENGGARA BARAT", "Bali_Nusa", -8.70, 116.28, "Lombok Tengah / Lombok Timur"),
    ("53", "NUSA TENGGARA TIMUR", "Bali_Nusa", -8.58, 120.47, "Manggarai / Kupang"),
    ("61", "KALIMANTAN BARAT", "Kalimantan", 1.36, 109.30, "Sambas / Kubu Raya"),
    ("62", "KALIMANTAN TENGAH", "Kalimantan", -2.95, 114.37, "Kapuas / Pulang Pisau"),
    ("63", "KALIMANTAN SELATAN", "Kalimantan", -3.08, 114.77, "Barito Kuala / Banjar"),
    ("64", "KALIMANTAN TIMUR", "Kalimantan", -0.44, 116.99, "Kutai Kartanegara / PPU"),
    ("65", "KALIMANTAN UTARA", "Kalimantan", 2.84, 117.37, "Bulungan / Nunukan"),
    ("71", "SULAWESI UTARA", "Sulawesi", 0.72, 124.25, "Bolaang Mongondow / Minahasa"),
    ("72", "SULAWESI TENGAH", "Sulawesi", -0.82, 120.17, "Parigi Moutong / Banggai"),
    ("73", "SULAWESI SELATAN", "Sulawesi", -4.54, 120.33, "Bone / Pinrang / Wajo"),
    ("74", "SULAWESI TENGGARA", "Sulawesi", -3.86, 122.05, "Konawe / Konawe Selatan"),
    ("75", "GORONTALO", "Sulawesi", 0.65, 122.98, "Gorontalo / Pohuwato"),
    ("76", "SULAWESI BARAT", "Sulawesi", -3.43, 119.34, "Polewali Mandar"),
    ("81", "MALUKU", "Maluku_Papua", -3.37, 127.08, "Buru / Maluku Tengah"),
    ("82", "MALUKU UTARA", "Maluku_Papua", 1.65, 127.99, "Halmahera Utara / Timur"),
    ("91", "PAPUA", "Maluku_Papua", -2.59, 140.52, "Jayapura / Keerom"),
    ("92", "PAPUA BARAT", "Maluku_Papua", -0.86, 134.06, "Manokwari"),
    ("93", "PAPUA SELATAN", "Maluku_Papua", -8.49, 140.40, "Merauke"),
    ("94", "PAPUA TENGAH", "Maluku_Papua", -3.36, 135.50, "Nabire"),
    ("95", "PAPUA PEGUNUNGAN", "Maluku_Papua", -4.09, 138.95, "Jayawijaya"),
    ("96", "PAPUA BARAT DAYA", "Maluku_Papua", -1.03, 131.33, "Sorong"),
]


def assign_productivity_class(val: float) -> str:
    """Klasifikasi 3 kelas berbasis ambang bulat (ku/ha)."""
    if val < 40.0:
        return "Rendah"
    if val <= 50.0:
        return "Sedang"
    return "Tinggi"


def main() -> None:
    raw_dir = Path("data/raw")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_df = pd.DataFrame(
        PROVINCE_META,
        columns=[
            "kode_provinsi",
            "nama_provinsi",
            "pulau_region",
            "lat",
            "lon",
            "titik_sentra",
        ],
    )
    meta_df.to_csv(out_dir / "province_coords.csv", index=False)

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "Tidak ada file CSV di data/raw/. Pindahkan 6 file BPS (2019-2024) ke folder data/raw/ dulu."
        )

    dfs = []
    for file_path in csv_files:
        match = re.search(r"(\d{4})\.csv$", file_path.name)
        if not match:
            print(f"[SKIP] Nama file tidak memuat tahun 4 digit: {file_path.name}")
            continue

        year = int(match.group(1))
        df = pd.read_csv(
            file_path,
            skiprows=4,
            header=None,
            names=["nama_provinsi", "luas_panen_ha", "produktivitas_ku_ha", "produksi_ton"],
        )
        df["nama_provinsi"] = df["nama_provinsi"].astype(str).str.strip().str.upper()
        df = df[df["nama_provinsi"] != "INDONESIA"].copy()
        df["tahun"] = year
        dfs.append(df)

    bps = pd.concat(dfs, ignore_index=True)

    for col in ["luas_panen_ha", "produktivitas_ku_ha", "produksi_ton"]:
        bps[col] = pd.to_numeric(bps[col].replace("-", np.nan), errors="coerce")

    unmatched = set(bps["nama_provinsi"].unique()) - set(meta_df["nama_provinsi"].unique())
    if unmatched:
        raise ValueError(f"Ada provinsi belum terpetakan di PROVINCE_META: {unmatched}")

    bps_clean = bps.dropna(subset=["produktivitas_ku_ha"]).copy()
    bps_clean = bps_clean.merge(meta_df, on="nama_provinsi", how="left")
    bps_clean = bps_clean.sort_values(["kode_provinsi", "tahun"]).reset_index(drop=True)

    # Fitur historis (lag-1 tahun sebelumnya), aman dari data leakage
    bps_clean["lag1_produktivitas_ku_ha"] = bps_clean.groupby("kode_provinsi")[
        "produktivitas_ku_ha"
    ].shift(1)

    # Proteksi structural break pemekaran Papua pada 2023
    mask_papua_2023 = (bps_clean["nama_provinsi"] == "PAPUA") & (bps_clean["tahun"] == 2023)
    bps_clean.loc[mask_papua_2023, "lag1_produktivitas_ku_ha"] = np.nan

    # Label target 3 kelas
    bps_clean["kelas_produktivitas"] = bps_clean["produktivitas_ku_ha"].apply(
        assign_productivity_class
    )

    out_path = out_dir / "bps_padi_clean_2019_2024.csv"
    bps_clean.to_csv(out_path, index=False)

    print(f"Berhasil menyimpan: {out_path}")
    print(f"Total baris valid : {len(bps_clean)}")
    print(f"Rentang tahun     : {bps_clean['tahun'].min()} - {bps_clean['tahun'].max()}")
    print("\nDistribusi kelas per tahun:")
    print(
        pd.crosstab(bps_clean["tahun"], bps_clean["kelas_produktivitas"])[
            ["Rendah", "Sedang", "Tinggi"]
        ]
    )


if __name__ == "__main__":
    main()