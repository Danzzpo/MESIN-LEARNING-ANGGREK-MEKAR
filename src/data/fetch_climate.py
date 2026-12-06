import calendar
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
PARAMS_LIST = [
    "PRECTOTCORR",       # Presipitasi rata-rata harian (mm/hari)
    "T2M",               # Suhu rata-rata 2m (C)
    "T2M_MAX",           # Suhu maksimum 2m (C)
    "RH2M",              # Kelembapan relatif (%)
    "ALLSKY_SFC_SW_DWN", # Radiasi matahari (MJ/m2/hari)
]


def fetch_province_climate(
    lat: float, lon: float, start_year: int = 2019, end_year: int = 2024
) -> dict:
    """Ambil data iklim bulanan dari NASA POWER untuk satu titik koordinat."""
    params = {
        "parameters": ",".join(PARAMS_LIST),
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start_year,
        "end": end_year,
        "format": "JSON",
    }
    resp = requests.get(NASA_POWER_URL, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()["properties"]["parameter"]


def aggregate_yearly_climate(
    raw_params: dict, kode_provinsi: str, years: list[int]
) -> list[dict]:
    """Agregasi data bulanan (bulan 01-12) menjadi fitur iklim tahunan."""
    rows = []
    for year in years:
        monthly_rain_mm = []
        t2m_vals, t2m_max_vals, rh_vals, rad_vals = [], [], [], []

        for month in range(1, 13):
            ym = f"{year}{month:02d}"
            days_in_month = calendar.monthrange(year, month)[1]

            def clean_val(param_name: str):
                v = raw_params.get(param_name, {}).get(ym, -999.0)
                return np.nan if (v is None or v <= -900) else float(v)

            pr = clean_val("PRECTOTCORR")
            if not np.isnan(pr):
                monthly_rain_mm.append(pr * days_in_month)

            t2m_vals.append(clean_val("T2M"))
            t2m_max_vals.append(clean_val("T2M_MAX"))
            rh_vals.append(clean_val("RH2M"))
            rad_vals.append(clean_val("ALLSKY_SFC_SW_DWN"))

        rain_arr = np.array(monthly_rain_mm, dtype=float)
        rows.append(
            {
                "kode_provinsi": str(kode_provinsi).zfill(2),
                "tahun": year,
                "curah_hujan_total_mm": (
                    float(np.nansum(rain_arr)) if len(rain_arr) == 12 else np.nan
                ),
                "curah_hujan_std_bulanan": (
                    float(np.nanstd(rain_arr, ddof=1)) if len(rain_arr) == 12 else np.nan
                ),
                "jumlah_bulan_kering": (
                    int(np.sum(rain_arr < 60.0)) if len(rain_arr) == 12 else np.nan
                ),
                "suhu_rata2_c": float(np.nanmean(t2m_vals)),
                "suhu_maks_rata2_c": float(np.nanmean(t2m_max_vals)),
                "kelembapan_rata2_pct": float(np.nanmean(rh_vals)),
                "radiasi_matahari_mj": float(np.nanmean(rad_vals)),
            }
        )
    return rows


def main() -> None:
    processed_dir = Path("data/processed")
    bps_path = processed_dir / "bps_padi_clean_2019_2024.csv"
    coords_path = processed_dir / "province_coords.csv"

    if not bps_path.exists() or not coords_path.exists():
        raise FileNotFoundError("Jalankan src/data/clean_bps.py terlebih dahulu.")

    bps_df = pd.read_csv(bps_path, dtype={"kode_provinsi": str})
    coords_df = pd.read_csv(coords_path, dtype={"kode_provinsi": str})

    years = sorted(bps_df["tahun"].unique().tolist())
    all_climate_rows = []

    print(
        f"Menarik data iklim NASA POWER untuk {len(coords_df)} provinsi ({years[0]}-{years[-1]})..."
    )
    for idx, row in coords_df.iterrows():
        kode = row["kode_provinsi"]
        nama = row["nama_provinsi"]
        try:
            raw_params = fetch_province_climate(row["lat"], row["lon"], years[0], years[-1])
            yearly_rows = aggregate_yearly_climate(raw_params, kode, years)
            all_climate_rows.extend(yearly_rows)
            print(f"[{idx + 1:02d}/{len(coords_df)}] OK - {nama}")
        except Exception as exc:
            print(f"[{idx + 1:02d}/{len(coords_df)}] GAGAL - {nama}: {exc}")
        time.sleep(0.4)

    climate_df = pd.DataFrame(all_climate_rows)
    climate_out = processed_dir / "climate_nasa_power_2019_2024.csv"
    climate_df.to_csv(climate_out, index=False)

    merged_df = bps_df.merge(climate_df, on=["kode_provinsi", "tahun"], how="left")
    merged_out = processed_dir / "dataset_padi_iklim_2019_2024.csv"
    merged_df.to_csv(merged_out, index=False)

    print("\n=== RINGKASAN PENGGABUNGAN ===")
    print(f"File iklim mentah : {climate_out} ({len(climate_df)} baris)")
    print(f"Dataset final     : {merged_out} ({len(merged_df)} baris, {merged_df.shape[1]} kolom)")
    print("\nJumlah missing value pada kolom fitur iklim:")
    climate_cols = [
        "curah_hujan_total_mm",
        "curah_hujan_std_bulanan",
        "jumlah_bulan_kering",
        "suhu_rata2_c",
        "suhu_maks_rata2_c",
        "kelembapan_rata2_pct",
        "radiasi_matahari_mj",
    ]
    print(merged_df[climate_cols].isna().sum())


if __name__ == "__main__":
    main()