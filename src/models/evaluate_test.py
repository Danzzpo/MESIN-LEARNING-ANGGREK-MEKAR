from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
CLASS_ORDER = ["Rendah", "Sedang", "Tinggi"]
TEST_YEAR = 2024

CLIMATE_COLS = [
    "curah_hujan_total_mm",
    "curah_hujan_std_bulanan",
    "jumlah_bulan_kering",
    "suhu_rata2_c",
    "suhu_maks_rata2_c",
    "kelembapan_rata2_pct",
    "radiasi_matahari_mj",
]


def assign_class(val: float) -> str:
    """Aturan pelabelan 3 kelas (ku/ha)."""
    if val < 40.0:
        return "Rendah"
    if val <= 50.0:
        return "Sedang"
    return "Tinggi"


def build_preprocessor(
    num_cols: list[str], cat_cols: list[str], scale_num: bool
) -> ColumnTransformer:
    """Preprocessing anti-leakage di dalam Pipeline."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    transformers = [("num", num_pipe, num_cols)]
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def ordered_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Susun kolom probabilitas agar selalu mengikuti urutan CLASS_ORDER."""
    probs = pipe.predict_proba(X)
    model_classes = list(pipe.classes_)
    idx = [model_classes.index(c) for c in CLASS_ORDER]
    return probs[:, idx]


def compute_metrics(
    y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray | None = None
) -> dict:
    """Hitung metrik evaluasi final pada Test Set 2024."""
    macro_f1 = f1_score(
        y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_true, y_pred, labels=CLASS_ORDER, average="weighted", zero_division=0
    )
    recalls = recall_score(
        y_true, y_pred, labels=CLASS_ORDER, average=None, zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    ll = (
        float(log_loss(y_true, y_proba, labels=CLASS_ORDER))
        if y_proba is not None
        else np.nan
    )
    return {
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "recall_rendah": float(recalls[0]),
        "recall_sedang": float(recalls[1]),
        "recall_tinggi": float(recalls[2]),
        "accuracy": float(acc),
        "log_loss": ll,
    }


def predict_persistence(test_df: pd.DataFrame, majority_class: str) -> np.ndarray:
    """Baseline domain: prediksi kelas 2024 sama dengan kelas tahun 2023."""
    preds = []
    for lag_val in test_df["lag1_produktivitas_ku_ha"]:
        if pd.isna(lag_val):
            preds.append(majority_class)
        else:
            preds.append(assign_class(float(lag_val)))
    return np.array(preds)


def plot_confusion_matrices(
    y_true: pd.Series,
    preds_map: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Visualisasi Confusion Matrix berdampingan untuk model utama, cold-start, dan persistence."""
    fig, axes = plt.subplots(1, len(preds_map), figsize=(15, 4.5))
    if len(preds_map) == 1:
        axes = [axes]

    for ax, (title, y_pred) in zip(axes, preds_map.items()):
        cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=CLASS_ORDER,
            yticklabels=CLASS_ORDER,
            ax=ax,
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual (2024)")

    fig.suptitle(
        "Confusion Matrix pada Test Set 2024 (n = 38 Provinsi)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_permutation_importance(perm_df: pd.DataFrame, out_path: Path) -> None:
    """Visualisasi Permutation Importance (penurunan Macro-F1 saat fitur diacak)."""
    plot_df = perm_df.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    y_pos = np.arange(len(plot_df))
    ax.barh(
        y_pos,
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
        color="#2a9d8f",
        alpha=0.9,
        capsize=4,
    )
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["feature"], fontsize=9.5)
    ax.set_xlabel("Rata-rata Penurunan Macro-F1 saat Fitur Diacak (30 pengulangan)")
    ax.set_title("Permutation Importance Model Utama (RandomForest C) pada Test Set 2024")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    data_path = Path("data/processed/dataset_padi_iklim_2019_2024.csv")
    report_dir = Path("reports")
    fig_dir = report_dir / "figures"
    artifact_dir = Path("artifacts")
    fig_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {data_path}")

    df = pd.read_csv(data_path, dtype={"kode_provinsi": str})
    train_all = df[df["tahun"] < TEST_YEAR].copy()
    test_df = df[df["tahun"] == TEST_YEAR].copy().reset_index(drop=True)

    print("=== FASE 6: EVALUASI FINAL TEST SET 2024 (LOCKED HOLDOUT) ===")
    print(f"Total Train (2019-2023): {len(train_all)} baris")
    print(f"Total Test  (2024)     : {len(test_df)} baris\n")

    y_test = test_df["kelas_produktivitas"]
    majority_cls = train_all["kelas_produktivitas"].mode().iloc[0]

    # 1. Baseline 1: Dummy Majority
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train_all[CLIMATE_COLS], train_all["kelas_produktivitas"])
    y_pred_dummy = dummy.predict(test_df[CLIMATE_COLS])

    # 2. Baseline 2: Persistence Lag-1
    y_pred_pers = predict_persistence(test_df, majority_cls)

    # 3. Model Pembanding Cold-Start: LogisticRegression (B_Iklim_Region)
    b_num_cols = CLIMATE_COLS
    b_cat_cols = ["pulau_region"]
    b_feat_cols = b_num_cols + b_cat_cols

    lr_cold_pipe = Pipeline(
        [
            ("prep", build_preprocessor(b_num_cols, b_cat_cols, scale_num=True)),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=1.0,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    lr_cold_pipe.fit(train_all[b_feat_cols], train_all["kelas_produktivitas"])
    y_pred_lr_b = lr_cold_pipe.predict(test_df[b_feat_cols])
    y_proba_lr_b = ordered_proba(lr_cold_pipe, test_df[b_feat_cols])

    # 4. Model Utama: RandomForest (C_Iklim_Region_Lag1)
    c_num_cols = CLIMATE_COLS + ["lag1_produktivitas_ku_ha"]
    c_cat_cols = ["pulau_region"]
    c_feat_cols = c_num_cols + c_cat_cols

    train_c = train_all.dropna(subset=["lag1_produktivitas_ku_ha"]).copy()
    rf_main_pipe = Pipeline(
        [
            ("prep", build_preprocessor(c_num_cols, c_cat_cols, scale_num=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=5,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    rf_main_pipe.fit(train_c[c_feat_cols], train_c["kelas_produktivitas"])
    y_pred_rf_c = rf_main_pipe.predict(test_df[c_feat_cols])
    y_proba_rf_c = ordered_proba(rf_main_pipe, test_df[c_feat_cols])

    # Ringkasan metrik Test Set 2024
    metrics_rows = [
        {
            "skenario": "C_Iklim_Region_Lag1",
            "model": "RandomForest (Utama)",
            "n_train": len(train_c),
            **compute_metrics(y_test, y_pred_rf_c, y_proba_rf_c),
        },
        {
            "skenario": "B_Iklim_Region",
            "model": "LogisticRegression (Cold-Start)",
            "n_train": len(train_all),
            **compute_metrics(y_test, y_pred_lr_b, y_proba_lr_b),
        },
        {
            "skenario": "Baseline",
            "model": "Persistence_Lag1",
            "n_train": len(train_all),
            **compute_metrics(y_test, y_pred_pers, None),
        },
        {
            "skenario": "Baseline",
            "model": "Dummy_Majority",
            "n_train": len(train_all),
            **compute_metrics(y_test, y_pred_dummy, None),
        },
    ]
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_out = report_dir / "test_2024_metrics.csv"
    metrics_df.to_csv(metrics_out, index=False)

    print("=== 1. PERBANDINGAN METRIK PADA TEST SET 2024 ===")
    print(metrics_df.round(4).to_string(index=False))

    print("\n=== 2. CLASSIFICATION REPORT: MODEL UTAMA (RandomForest C) ===")
    print(
        classification_report(
            y_test, y_pred_rf_c, labels=CLASS_ORDER, digits=4, zero_division=0
        )
    )

    # Error Analysis detail per provinsi
    pred_df = test_df[
        [
            "kode_provinsi",
            "nama_provinsi",
            "pulau_region",
            "tahun",
            "produktivitas_ku_ha",
            "lag1_produktivitas_ku_ha",
            "kelas_produktivitas",
        ]
    ].copy()
    pred_df["perubahan_yoy"] = (
        pred_df["produktivitas_ku_ha"] - pred_df["lag1_produktivitas_ku_ha"]
    ).round(2)
    pred_df["pred_rf_utama"] = y_pred_rf_c
    pred_df["prob_rendah"] = y_proba_rf_c[:, 0].round(3)
    pred_df["prob_sedang"] = y_proba_rf_c[:, 1].round(3)
    pred_df["prob_tinggi"] = y_proba_rf_c[:, 2].round(3)
    pred_df["pred_lr_coldstart"] = y_pred_lr_b
    pred_df["pred_persistence"] = y_pred_pers
    pred_df["benar_rf_utama"] = pred_df["kelas_produktivitas"] == pred_df["pred_rf_utama"]

    preds_out = report_dir / "test_2024_predictions.csv"
    pred_df.to_csv(preds_out, index=False)

    errors_df = pred_df[~pred_df["benar_rf_utama"]].copy()
    errors_out = report_dir / "test_2024_errors.csv"
    errors_df.to_csv(errors_out, index=False)

    print(f"=== 3. ERROR ANALYSIS MODEL UTAMA (SALAH PREDIKSI: {len(errors_df)} dari {len(pred_df)} PROVINSI) ===")
    if len(errors_df) > 0:
        cols_show = [
            "nama_provinsi",
            "pulau_region",
            "lag1_produktivitas_ku_ha",
            "produktivitas_ku_ha",
            "perubahan_yoy",
            "kelas_produktivitas",
            "pred_rf_utama",
            "prob_rendah",
            "prob_sedang",
            "prob_tinggi",
        ]
        print(errors_df[cols_show].to_string(index=False))
    else:
        print("Tidak ada kesalahan prediksi pada Test Set 2024.")

    # Evaluasi per subgroup (Region)
    subgroup_rows = []
    for region, grp in pred_df.groupby("pulau_region"):
        subgroup_rows.append(
            {
                "pulau_region": region,
                "jumlah_provinsi": len(grp),
                "benar_rf": int(grp["benar_rf_utama"].sum()),
                "accuracy_rf": float(grp["benar_rf_utama"].mean()),
                "benar_persistence": int(
                    (grp["kelas_produktivitas"] == grp["pred_persistence"]).sum()
                ),
                "accuracy_persistence": float(
                    (grp["kelas_produktivitas"] == grp["pred_persistence"]).mean()
                ),
            }
        )
    subgroup_df = pd.DataFrame(subgroup_rows).sort_values("accuracy_rf")
    subgroup_out = report_dir / "test_2024_subgroup_region.csv"
    subgroup_df.to_csv(subgroup_out, index=False)

    print("\n=== 4. PERFORMA PER SUBGROUP (PULAU / REGION) PADA 2024 ===")
    print(subgroup_df.round(4).to_string(index=False))

    # Interpretabilitas: Permutation Importance pada Test Set 2024
    perm = permutation_importance(
        rf_main_pipe,
        test_df[c_feat_cols],
        y_test,
        scoring="f1_macro",
        n_repeats=30,
        random_state=RANDOM_SEED,
    )
    perm_df = pd.DataFrame(
        {
            "feature": c_feat_cols,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    perm_out = report_dir / "test_2024_permutation_importance.csv"
    perm_df.to_csv(perm_out, index=False)

    print("\n=== 5. PERMUTATION IMPORTANCE (MODEL UTAMA, SCORING = MACRO-F1) ===")
    print(perm_df.round(4).to_string(index=False))

    # Simpan grafik evaluasi
    cm_fig = fig_dir / "04_confusion_matrix_test_2024.png"
    plot_confusion_matrices(
        y_test,
        {
            "RandomForest (Utama: C)": y_pred_rf_c,
            "LogisticReg (Cold-Start: B)": y_pred_lr_b,
            "Baseline: Persistence Lag-1": y_pred_pers,
        },
        cm_fig,
    )

    imp_fig = fig_dir / "05_feature_importance_test_2024.png"
    plot_permutation_importance(perm_df, imp_fig)

    # Simpan artefak model & metadata untuk reproduksibilitas & inferensi
    rf_artifact = artifact_dir / "rf_padi_iklim_lag1_v1.joblib"
    lr_artifact = artifact_dir / "lr_padi_iklim_region_v1.joblib"
    joblib.dump(rf_main_pipe, rf_artifact)
    joblib.dump(lr_cold_pipe, lr_artifact)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "random_seed": RANDOM_SEED,
        "dataset": str(data_path),
        "train_years": [2019, 2020, 2021, 2022, 2023],
        "test_year": TEST_YEAR,
        "class_order": CLASS_ORDER,
        "class_thresholds_ku_ha": {"Rendah": "< 40.0", "Sedang": "40.0 - 50.0", "Tinggi": "> 50.0"},
        "models": {
            "primary": {
                "name": "RandomForestClassifier",
                "scenario": "C_Iklim_Region_Lag1",
                "features": c_feat_cols,
                "artifact_path": str(rf_artifact),
                "test_2024_metrics": metrics_rows[0],
            },
            "cold_start": {
                "name": "LogisticRegression",
                "scenario": "B_Iklim_Region",
                "features": b_feat_cols,
                "artifact_path": str(lr_artifact),
                "test_2024_metrics": metrics_rows[1],
            },
        },
    }
    meta_out = artifact_dir / "model_metadata.json"
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== 6. ARTEFAK & LAPORAN FASE 6 TERSIMPAN ===")
    for p in [
        rf_artifact,
        lr_artifact,
        meta_out,
        metrics_out,
        preds_out,
        errors_out,
        subgroup_out,
        perm_out,
        cm_fig,
        imp_fig,
    ]:
        print(f"- {p}")


if __name__ == "__main__":
    main()