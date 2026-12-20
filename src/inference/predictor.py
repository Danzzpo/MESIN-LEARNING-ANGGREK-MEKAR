from pathlib import Path
from typing import Any
import joblib
import pandas as pd

CLASS_ORDER = ["Rendah", "Sedang", "Tinggi"]

CLIMATE_COLS = [
    "curah_hujan_total_mm",
    "curah_hujan_std_bulanan",
    "jumlah_bulan_kering",
    "suhu_rata2_c",
    "suhu_maks_rata2_c",
    "kelembapan_rata2_pct",
    "radiasi_matahari_mj",
]

PRIMARY_FEATURES = CLIMATE_COLS + ["lag1_produktivitas_ku_ha", "pulau_region"]
COLD_START_FEATURES = CLIMATE_COLS + ["pulau_region"]

ARTIFACTS_DIR = Path("artifacts")
PRIMARY_MODEL_PATH = ARTIFACTS_DIR / "rf_padi_iklim_lag1_v1.joblib"
COLD_START_MODEL_PATH = ARTIFACTS_DIR / "lr_padi_iklim_region_v1.joblib"
DATASET_PATH = Path("data/processed/dataset_padi_iklim_2019_2024.csv")


def assign_class(val: float) -> str:
    """Aturan pelabelan 3 kelas produktivitas (ku/ha)."""
    if val < 40.0:
        return "Rendah"
    if val <= 50.0:
        return "Sedang"
    return "Tinggi"


def load_reference_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Muat dataset gabungan 2019-2024 untuk preset provinsi/tahun di MVP."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset referensi tidak ditemukan di {path}. Jalankan pipeline data dulu."
        )
    return pd.read_csv(path, dtype={"kode_provinsi": str})


def load_models() -> tuple[Any, Any]:
    """Muat kedua artefak pipeline model dari folder artifacts/."""
    if not PRIMARY_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model utama tidak ditemukan: {PRIMARY_MODEL_PATH}")
    if not COLD_START_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model cold-start tidak ditemukan: {COLD_START_MODEL_PATH}"
        )
    primary_model = joblib.load(PRIMARY_MODEL_PATH)
    cold_model = joblib.load(COLD_START_MODEL_PATH)
    return primary_model, cold_model


def ordered_probabilities(model: Any, X: pd.DataFrame) -> dict[str, float]:
    """Ambil probabilitas prediksi dalam urutan tetap: Rendah, Sedang, Tinggi."""
    probs = model.predict_proba(X)[0]
    classes = list(model.classes_)
    return {cls: float(probs[classes.index(cls)]) for cls in CLASS_ORDER}


def predict_single(
    input_data: dict[str, Any],
    use_cold_start: bool = False,
    primary_model: Any | None = None,
    cold_model: Any | None = None,
) -> dict[str, Any]:
    """Prediksi kelas produktivitas untuk 1 observasi (provinsi & tahun).

    Jika use_cold_start=True atau lag1_produktivitas_ku_ha kosong (None/NaN),
    sistem otomatis memakai model Cold-Start (LogisticRegression).
    """
    if primary_model is None or cold_model is None:
        primary_model, cold_model = load_models()

    lag_val = input_data.get("lag1_produktivitas_ku_ha")
    has_lag = lag_val is not None and not pd.isna(lag_val)

    if use_cold_start or not has_lag:
        active_mode = "Cold-Start (Tanpa Histori)"
        active_model_name = "LogisticRegression (B_Iklim_Region)"
        model = cold_model
        features = COLD_START_FEATURES
        baseline_pred = "Tidak tersedia (butuh data produktivitas tahun lalu)"
    else:
        active_mode = "Utama (Dengan Histori Lag-1)"
        active_model_name = "RandomForest (C_Iklim_Region_Lag1)"
        model = primary_model
        features = PRIMARY_FEATURES
        baseline_pred = assign_class(float(lag_val))

    row = {col: input_data[col] for col in features}
    X_df = pd.DataFrame([row])

    pred_class = str(model.predict(X_df)[0])
    proba_map = ordered_probabilities(model, X_df)

    return {
        "mode": active_mode,
        "model_name": active_model_name,
        "predicted_class": pred_class,
        "probabilities": proba_map,
        "baseline_persistence": baseline_pred,
    }