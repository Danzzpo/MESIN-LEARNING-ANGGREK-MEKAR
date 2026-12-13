from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

CLIMATE_COLS = [
    "curah_hujan_total_mm",
    "curah_hujan_std_bulanan",
    "jumlah_bulan_kering",
    "suhu_rata2_c",
    "suhu_maks_rata2_c",
    "kelembapan_rata2_pct",
    "radiasi_matahari_mj",
]

CLASS_ORDER = ["Rendah", "Sedang", "Tinggi"]


def check_plausible_ranges(df: pd.DataFrame) -> None:
    """Cek apakah ada nilai iklim yang secara fisik tidak masuk akal untuk Indonesia."""
    rules = {
        "curah_hujan_total_mm": (300, 6000),
        "jumlah_bulan_kering": (0, 12),
        "suhu_rata2_c": (10, 35),
        "suhu_maks_rata2_c": (15, 42),
        "kelembapan_rata2_pct": (30, 100),
        "radiasi_matahari_mj": (5, 30),
    }
    print("\n=== 3. CEK KEWAJARAN NILAI IKLIM (SELURUH DATA 2019-2024) ===")
    any_flag = False
    for col, (lo, hi) in rules.items():
        flagged = df[(df[col] < lo) | (df[col] > hi)]
        if len(flagged) > 0:
            any_flag = True
            print(f"[PERHATIAN] {col} di luar rentang [{lo}, {hi}]: {len(flagged)} baris")
            print(
                flagged[["nama_provinsi", "tahun", col]]
                .head(5)
                .to_string(index=False)
            )
    if not any_flag:
        print("Semua fitur iklim berada dalam rentang fisik wajar untuk wilayah Indonesia.")


def plot_climate_by_class(train_df: pd.DataFrame, out_path: Path) -> None:
    """Visualisasi sebaran fitur iklim utama per kelas produktivitas (khusus data 2019-2023)."""
    plot_cols = [
        ("curah_hujan_total_mm", "Curah Hujan Total (mm/tahun)"),
        ("jumlah_bulan_kering", "Jumlah Bulan Kering (<60 mm)"),
        ("suhu_rata2_c", "Suhu Rata-rata (C)"),
        ("suhu_maks_rata2_c", "Suhu Maksimum Rata-rata (C)"),
        ("kelembapan_rata2_pct", "Kelembapan Relatif (%)"),
        ("radiasi_matahari_mj", "Radiasi Matahari (MJ/m2/hari)"),
    ]
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for ax, (col, label) in zip(axes, plot_cols):
        sns.boxplot(
            data=train_df,
            x="kelas_produktivitas",
            y=col,
            hue="kelas_produktivitas",
            order=CLASS_ORDER,
            hue_order=CLASS_ORDER,
            palette=["#e76f51", "#e9c46a", "#2a9d8f"],
            legend=False,
            ax=ax,
        )
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")

    fig.suptitle(
        "Sebaran Fitur Iklim per Kelas Produktivitas (Data Train/Val: 2019-2023)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(train_df: pd.DataFrame, out_path: Path) -> None:
    """Heatmap korelasi Spearman fitur iklim & lag-1 terhadap produktivitas (2019-2023)."""
    cols = CLIMATE_COLS + ["lag1_produktivitas_ku_ha", "produktivitas_ku_ha"]
    corr = train_df[cols].corr(method="spearman")

    sns.set_style("white")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("Korelasi Spearman Fitur vs Produktivitas (Data 2019-2023)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    data_path = Path("data/processed/dataset_padi_iklim_2019_2024.csv")
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {data_path}")

    df = pd.read_csv(data_path, dtype={"kode_provinsi": str})

    print("=== 1. AUDIT STRUKTUR & INTEGRITAS ===")
    print(f"Shape dataset          : {df.shape[0]} baris x {df.shape[1]} kolom")
    print(f"Duplikasi (prov, tahun): {df.duplicated(subset=['kode_provinsi', 'tahun']).sum()}")
    print(f"Rentang tahun          : {df['tahun'].min()} - {df['tahun'].max()}")

    print("\n=== 2. AUDIT MISSING VALUES ===")
    na_counts = df.isna().sum()
    print(na_counts[na_counts > 0].to_string() if (na_counts > 0).any() else "Tidak ada missing value.")
    print("\nMissing lag1_produktivitas_ku_ha per tahun:")
    print(df.groupby("tahun")["lag1_produktivitas_ku_ha"].apply(lambda s: s.isna().sum()).to_string())

    check_plausible_ranges(df)

    print("\n=== 4. STATISTIK DESKRIPTIF FITUR IKLIM (SELURUH DATA) ===")
    print(df[CLIMATE_COLS].describe().round(2).T[["min", "mean", "50%", "max", "std"]].to_string())

    # Analisis hubungan fitur vs target HANYA pada 2019-2023 (2024 dikunci sebagai Test Set)
    train_df = df[df["tahun"] <= 2023].copy()
    test_df = df[df["tahun"] == 2024].copy()

    print("\n=== 5. RINGKASAN SPLIT KRONOLOGIS ===")
    print(f"Train/Val (2019-2023): {len(train_df)} baris")
    print(f"Test Set  (2024)     : {len(test_df)} baris (dikunci untuk evaluasi akhir)")

    print("\n=== 6. RATA-RATA FITUR IKLIM PER KELAS (KHUSUS 2019-2023) ===")
    class_summary = (
        train_df.groupby("kelas_produktivitas")[CLIMATE_COLS + ["produktivitas_ku_ha"]]
        .mean()
        .reindex(CLASS_ORDER)
        .round(2)
    )
    print(class_summary.T.to_string())

    print("\n=== 7. DISTRIBUSI KELAS PER REGION (KHUSUS 2019-2023) ===")
    region_ct = pd.crosstab(train_df["pulau_region"], train_df["kelas_produktivitas"])
    for cls in CLASS_ORDER:
        if cls not in region_ct.columns:
            region_ct[cls] = 0
    print(region_ct[CLASS_ORDER].to_string())

    print("\n=== 8. KORELASI SPEARMAN TERHADAP PRODUKTIVITAS (KHUSUS 2019-2023) ===")
    corr_cols = CLIMATE_COLS + ["lag1_produktivitas_ku_ha"]
    corrs = (
        train_df[corr_cols]
        .corrwith(train_df["produktivitas_ku_ha"], method="spearman")
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .round(3)
    )
    print(corrs.to_string())

    fig1 = fig_dir / "01_climate_by_class_train.png"
    fig2 = fig_dir / "02_correlation_heatmap_train.png"
    plot_climate_by_class(train_df, fig1)
    plot_correlation_heatmap(train_df, fig2)

    print("\n=== 9. GRAFIK ANALITIS TERSIMPAN ===")
    print(f"- {fig1}")
    print(f"- {fig2}")


if __name__ == "__main__":
    main()