import pandas as pd
import streamlit as st

from src.inference.predictor import (
    CLASS_ORDER,
    load_models,
    load_reference_dataset,
    predict_single,
)

st.set_page_config(
    page_title="Prediksi Produktivitas Padi Indonesia",
    page_icon="🌾",
    layout="wide",
)


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def get_dataset():
    return load_reference_dataset()


CLASS_INFO = {
    "Rendah": {
        "rentang": "< 40 ku/ha",
        "warna": "#e76f51",
        "saran": (
            "Masuk kategori prioritas skrining awal. Perlu pengecekan lapangan terkait "
            "irigasi, drainase, ketersediaan benih/pupuk, atau anomali cuaca lokal."
        ),
    },
    "Sedang": {
        "rentang": "40 - 50 ku/ha",
        "warna": "#e9c46a",
        "saran": (
            "Berada pada tingkat produktivitas menengah. Perhatikan bila probabilitas "
            "kelas Rendah ikut tinggi (wilayah di dekat batas ambang 40 ku/ha)."
        ),
    },
    "Tinggi": {
        "rentang": "> 50 ku/ha",
        "warna": "#2a9d8f",
        "saran": (
            "Profil sentra produktivitas tinggi. Fokus utama adalah menjaga kestabilan "
            "pasokan air dan antisipasi gangguan cuaca ekstrem musiman."
        ),
    },
}


def main() -> None:
    st.title("🌾 Skrining Tingkat Produktivitas Panen Padi per Provinsi")
    st.caption(
        "MVP Pameran UAS | Data BPS (2019-2024) + Iklim NASA POWER | "
        "Model Utama: RandomForest & Model Cold-Start: LogisticRegression"
    )

    try:
        primary_model, cold_model = get_models()
        df = get_dataset()
    except Exception as exc:
        st.error(f"Gagal memuat artefak model atau dataset: {exc}")
        st.stop()

    # Sidebar: pilih preset provinsi dan tahun
    st.sidebar.header("1. Pilih Provinsi & Tahun")
    provinces = sorted(df["nama_provinsi"].unique().tolist())
    default_prov_idx = provinces.index("JAWA TIMUR") if "JAWA TIMUR" in provinces else 0
    selected_prov = st.sidebar.selectbox("Provinsi", provinces, index=default_prov_idx)

    prov_df = df[df["nama_provinsi"] == selected_prov].sort_values("tahun")
    available_years = prov_df["tahun"].tolist()
    year_options = [f"{y} (Data Historis)" for y in available_years] + [
        "2025 (Simulasi Prediksi Baru)"
    ]
    selected_year_label = st.sidebar.selectbox(
        "Tahun / Skenario", year_options, index=len(year_options) - 2
    )

    is_simulation = selected_year_label.startswith("2025")
    if is_simulation:
        ref_row = prov_df.iloc[-1]
        default_lag1 = float(ref_row["produktivitas_ku_ha"])
        actual_label = None
        actual_prod = None
    else:
        selected_year = int(selected_year_label.split()[0])
        ref_row = prov_df[prov_df["tahun"] == selected_year].iloc[0]
        default_lag1 = (
            float(ref_row["lag1_produktivitas_ku_ha"])
            if pd.notna(ref_row["lag1_produktivitas_ku_ha"])
            else 45.0
        )
        actual_label = str(ref_row["kelas_produktivitas"])
        actual_prod = float(ref_row["produktivitas_ku_ha"])

    region_options = sorted(df["pulau_region"].unique().tolist())
    default_region = str(ref_row["pulau_region"])

    use_cold_start = st.sidebar.checkbox(
        "Mode Cold-Start (tanpa data panen tahun lalu)",
        value=(not is_simulation and pd.isna(ref_row["lag1_produktivitas_ku_ha"])),
        help=(
            "Aktifkan jika provinsi/wilayah belum punya catatan produktivitas tahun sebelumnya "
            "(misalnya wilayah pemekaran baru). Sistem akan memakai LogisticRegression."
        ),
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "Tips: Pilih provinsi untuk mengisi nilai iklim secara otomatis, lalu ubah "
        "angka di panel input bila ingin mencoba simulasi skenario cuaca kering/basah."
    )

    # Panel Input Utama & Hasil
    col_input, col_result = st.columns([1.15, 1.0], gap="large")

    with col_input:
        st.subheader(f"2. Parameter Input: {selected_prov} ({selected_year_label})")
        pulau_region = st.selectbox(
            "Wilayah / Region",
            region_options,
            index=region_options.index(default_region),
        )

        lag1_val = None
        if not use_cold_start:
            lag1_val = st.number_input(
                "Produktivitas Tahun Sebelumnya (ku/ha)",
                min_value=15.0,
                max_value=80.0,
                value=round(default_lag1, 2),
                step=0.5,
                help="1 kuintal/ha = 100 kg gabah kering giling per hektare.",
            )
        else:
            st.warning(
                "Mode Cold-Start aktif: fitur produktivitas tahun lalu tidak dipakai. "
                "Prediksi hanya memakai iklim dan region."
            )

        c1, c2 = st.columns(2)
        with c1:
            curah_hujan_total = st.number_input(
                "Curah Hujan Total (mm/tahun)",
                min_value=500.0,
                max_value=6000.0,
                value=round(float(ref_row["curah_hujan_total_mm"]), 2),
                step=50.0,
            )
            curah_hujan_std = st.number_input(
                "Std Curah Hujan Bulanan (mm)",
                min_value=10.0,
                max_value=350.0,
                value=round(float(ref_row["curah_hujan_std_bulanan"]), 2),
                step=5.0,
            )
            bulan_kering = st.slider(
                "Jumlah Bulan Kering (< 60 mm/bulan)",
                min_value=0,
                max_value=12,
                value=int(ref_row["jumlah_bulan_kering"]),
            )
            radiasi_matahari = st.number_input(
                "Radiasi Matahari (MJ/m2/hari)",
                min_value=10.0,
                max_value=26.0,
                value=round(float(ref_row["radiasi_matahari_mj"]), 2),
                step=0.2,
            )

        with c2:
            suhu_rata2 = st.number_input(
                "Suhu Rata-rata Tahunan (C)",
                min_value=10.0,
                max_value=35.0,
                value=round(float(ref_row["suhu_rata2_c"]), 2),
                step=0.2,
            )
            suhu_maks = st.number_input(
                "Suhu Maksimum Rata-rata (C)",
                min_value=15.0,
                max_value=42.0,
                value=round(float(ref_row["suhu_maks_rata2_c"]), 2),
                step=0.2,
            )
            kelembapan = st.slider(
                "Kelembapan Relatif Rata-rata (%)",
                min_value=50.0,
                max_value=100.0,
                value=round(float(ref_row["kelembapan_rata2_pct"]), 1),
                step=0.5,
            )

    input_payload = {
        "pulau_region": pulau_region,
        "lag1_produktivitas_ku_ha": lag1_val,
        "curah_hujan_total_mm": curah_hujan_total,
        "curah_hujan_std_bulanan": curah_hujan_std,
        "jumlah_bulan_kering": bulan_kering,
        "suhu_rata2_c": suhu_rata2,
        "suhu_maks_rata2_c": suhu_maks,
        "kelembapan_rata2_pct": kelembapan,
        "radiasi_matahari_mj": radiasi_matahari,
    }

    result = predict_single(
        input_payload,
        use_cold_start=use_cold_start,
        primary_model=primary_model,
        cold_model=cold_model,
    )

    with col_result:
        st.subheader("3. Hasil Prediksi Model")
        pred_cls = result["predicted_class"]
        info = CLASS_INFO[pred_cls]

        st.markdown(
            f"""
            <div style="padding: 18px; border-radius: 10px; background-color: {info['warna']}22;
                        border-left: 6px solid {info['warna']}; margin-bottom: 14px;">
                <div style="font-size: 14px; opacity: 0.85;">Prediksi Kelas Produktivitas</div>
                <div style="font-size: 32px; font-weight: 700; color: {info['warna']};">
                    {pred_cls} ({info['rentang']})
                </div>
                <div style="font-size: 13px; margin-top: 6px;">
                    Mode Aktif: <b>{result['mode']}</b> | Model: <code>{result['model_name']}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("**Probabilitas per Kelas:**")
        prob_df = pd.DataFrame(
            {
                "Kelas": CLASS_ORDER,
                "Probabilitas (%)": [
                    round(result["probabilities"][c] * 100, 1) for c in CLASS_ORDER
                ],
            }
        ).set_index("Kelas")
        st.bar_chart(prob_df, height=210)

        m1, m2 = st.columns(2)
        with m1:
            st.metric(
                label="Pembanding Baseline (Tahun Lalu)",
                value=result["baseline_persistence"]
                if not use_cold_start
                else "N/A (Cold-Start)",
            )
        with m2:
            if actual_label is not None:
                st.metric(
                    label=f"Aktual BPS ({selected_year_label.split()[0]})",
                    value=f"{actual_label} ({actual_prod:.2f} ku/ha)",
                )
            else:
                st.metric(label="Aktual BPS (2025)", value="Belum rilis (Simulasi)")

        st.info(f"**Interpretasi Ringkas:** {info['saran']}")

    # Bagian transparansi evaluasi & batasan (selaras dengan catatan dosen & model card)
    st.markdown("---")
    with st.expander("Ringkasan Evaluasi Jujur & Batasan Model (Wajib Dibaca)"):
        st.markdown(
            """
            * **Perbandingan Jujur vs Baseline (`Persistence_Lag1`):**
              * Pada Validasi Kronologis 2021-2023, Macro-F1 `RandomForest` (`0.766 +/- 0.035`) hampir setara dengan baseline tebak tahun lalu (`0.756 +/- 0.151`).
              * **Keunggulan nyata model ML** ada pada **Recall kelas Rendah** (`0.921` vs `0.810` di CV; `1.000` vs `0.889` di Test Set 2024) dan **kestabilan lintas tahun** (`std 0.035` vs `0.151`), serta tetap dapat memprediksi lewat mode *Cold-Start* saat data tahun lalu belum ada.
              * **Trade-off yang perlu diketahui:** Pada tahun stabil (2024), baseline unggul secara keseluruhan (`Macro-F1 0.924` vs `0.812`) karena pembobotan seimbang (`class_weight="balanced"`) menggeser 7 provinsi kelas `Sedang` di sekitar batas 40 dan 50 ku/ha.
            * **Batasan Penggunaan:** Model ini adalah alat bantu **skrining awal tingkat provinsi**, bukan pengganti survei lapangan atau dasar tunggal keputusan anggaran. Data iklim masih diwakili satu titik sentra padi per provinsi dan belum memasukkan variabel irigasi, jenis tanah, atau pupuk.
            """
        )


if __name__ == "__main__":
    main()