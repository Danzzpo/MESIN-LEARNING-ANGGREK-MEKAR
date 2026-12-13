import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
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

# Expanding Window Cross-Validation khusus 2019-2023 (2024 dikunci untuk Fase 6)
CV_FOLDS = [
    {"fold": 1, "train_years": [2019, 2020], "val_year": 2021},
    {"fold": 2, "train_years": [2019, 2020, 2021], "val_year": 2022},
    {"fold": 3, "train_years": [2019, 2020, 2021, 2022], "val_year": 2023},
]


def assign_class(val: float) -> str:
    """Aturan pelabelan 3 kelas yang sama dengan clean_bps.py."""
    if val < 40.0:
        return "Rendah"
    if val <= 50.0:
        return "Sedang"
    return "Tinggi"


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Hitung metrik utama: Macro-F1, Recall per kelas, dan Accuracy."""
    macro_f1 = f1_score(
        y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0
    )
    recalls = recall_score(
        y_true, y_pred, labels=CLASS_ORDER, average=None, zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    return {
        "macro_f1": float(macro_f1),
        "recall_rendah": float(recalls[0]),
        "recall_sedang": float(recalls[1]),
        "recall_tinggi": float(recalls[2]),
        "accuracy": float(acc),
    }


def predict_persistence(val_df: pd.DataFrame, majority_class: str) -> np.ndarray:
    """Baseline domain: tebak kelas tahun t sama dengan kelas tahun t-1."""
    preds = []
    for lag_val in val_df["lag1_produktivitas_ku_ha"]:
        if pd.isna(lag_val):
            preds.append(majority_class)
        else:
            preds.append(assign_class(float(lag_val)))
    return np.array(preds)


def build_preprocessor(
    num_cols: list[str], cat_cols: list[str], scale_num: bool
) -> ColumnTransformer:
    """Preprocessing di dalam Pipeline agar fit HANYA dilakukan di training fold."""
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


def get_candidate_models() -> dict:
    """Kandidat model klasik dengan regularisasi wajar untuk sampel kecil."""
    return {
        "LogisticRegression": (
            LogisticRegression(
                max_iter=1000,
                C=1.0,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
            True,
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=5,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
            False,
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=3,
                random_state=RANDOM_SEED,
            ),
            False,
        ),
    }


def plot_cv_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Grafik batang horizontal perbandingan Macro-F1 rata-rata (+- std) antar model."""
    plot_df = summary_df.sort_values("macro_f1_mean", ascending=True).copy()
    plot_df["label"] = plot_df["skenario"] + " | " + plot_df["model"]

    color_map = {
        "Baseline": "#6c757d",
        "A_Iklim_Saja": "#e76f51",
        "B_Iklim_Region": "#e9c46a",
        "C_Iklim_Region_Lag1": "#2a9d8f",
    }
    colors = [color_map.get(s, "#457b9d") for s in plot_df["skenario"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(plot_df))
    ax.barh(
        y_pos,
        plot_df["macro_f1_mean"],
        xerr=plot_df["macro_f1_std"].fillna(0.0),
        color=colors,
        alpha=0.9,
        capsize=4,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["label"], fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Macro-F1 Score (Rata-rata 3 Fold: Val 2021, 2022, 2023)")
    ax.set_title("Perbandingan Baseline vs Kandidat Model (Expanding Window CV)")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Garis rujukan baseline Persistence
    pers_row = summary_df[summary_df["model"] == "Persistence_Lag1"]
    if not pers_row.empty:
        pers_score = float(pers_row["macro_f1_mean"].iloc[0])
        ax.axvline(
            pers_score,
            color="#1d3557",
            linestyle="--",
            linewidth=1.3,
            label=f"Persistence Baseline ({pers_score:.3f})",
        )
        ax.legend(loc="lower right", fontsize=9)

    for idx, val in enumerate(plot_df["macro_f1_mean"]):
        ax.text(val + 0.015, idx, f"{val:.3f}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    data_path = Path("data/processed/dataset_padi_iklim_2019_2024.csv")
    report_dir = Path("reports")
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {data_path}")

    df = pd.read_csv(data_path, dtype={"kode_provinsi": str})
    dev_df = df[df["tahun"] <= 2023].copy()

    print("=== FASE 4-5: VALIDASI KRONOLOGIS (EXPANDING WINDOW CV: 2019-2023) ===")
    print("Catatan: Data tahun 2024 (38 baris) dikunci dan TIDAK digunakan di script ini.\n")

    fold_records = []

    # 1. Evaluasi 2 Baseline Wajib
    for fold_cfg in CV_FOLDS:
        train_df = dev_df[dev_df["tahun"].isin(fold_cfg["train_years"])].copy()
        val_df = dev_df[dev_df["tahun"] == fold_cfg["val_year"]].copy()

        # Baseline 1: Dummy (kelas mayoritas di training fold)
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(train_df[CLIMATE_COLS], train_df["kelas_produktivitas"])
        y_pred_dummy = dummy.predict(val_df[CLIMATE_COLS])
        m_dummy = evaluate_predictions(val_df["kelas_produktivitas"], y_pred_dummy)
        fold_records.append(
            {
                "skenario": "Baseline",
                "model": "Dummy_Majority",
                "fold": fold_cfg["fold"],
                "val_year": fold_cfg["val_year"],
                "n_train": len(train_df),
                "n_val": len(val_df),
                **m_dummy,
            }
        )

        # Baseline 2: Persistence (kelas tahun ini = kelas tahun lalu)
        majority_cls = train_df["kelas_produktivitas"].mode().iloc[0]
        y_pred_pers = predict_persistence(val_df, majority_cls)
        m_pers = evaluate_predictions(val_df["kelas_produktivitas"], y_pred_pers)
        fold_records.append(
            {
                "skenario": "Baseline",
                "model": "Persistence_Lag1",
                "fold": fold_cfg["fold"],
                "val_year": fold_cfg["val_year"],
                "n_train": len(train_df),
                "n_val": len(val_df),
                **m_pers,
            }
        )

    # 2. Evaluasi 3 Skenario Fitur x 3 Kandidat Model
    scenarios = [
        {
            "name": "A_Iklim_Saja",
            "num_cols": CLIMATE_COLS,
            "cat_cols": [],
            "drop_na_lag_in_train": False,
        },
        {
            "name": "B_Iklim_Region",
            "num_cols": CLIMATE_COLS,
            "cat_cols": ["pulau_region"],
            "drop_na_lag_in_train": False,
        },
        {
            "name": "C_Iklim_Region_Lag1",
            "num_cols": CLIMATE_COLS + ["lag1_produktivitas_ku_ha"],
            "cat_cols": ["pulau_region"],
            "drop_na_lag_in_train": True,
        },
    ]

    candidates = get_candidate_models()

    for sc in scenarios:
        feature_cols = sc["num_cols"] + sc["cat_cols"]
        for model_name, (estimator, scale_num) in candidates.items():
            for fold_cfg in CV_FOLDS:
                train_df = dev_df[dev_df["tahun"].isin(fold_cfg["train_years"])].copy()
                if sc["drop_na_lag_in_train"]:
                    train_df = train_df.dropna(subset=["lag1_produktivitas_ku_ha"]).copy()
                val_df = dev_df[dev_df["tahun"] == fold_cfg["val_year"]].copy()

                preprocessor = build_preprocessor(
                    sc["num_cols"], sc["cat_cols"], scale_num
                )
                pipe = Pipeline([("prep", preprocessor), ("clf", estimator)])
                pipe.fit(train_df[feature_cols], train_df["kelas_produktivitas"])

                y_pred = pipe.predict(val_df[feature_cols])
                metrics = evaluate_predictions(val_df["kelas_produktivitas"], y_pred)
                fold_records.append(
                    {
                        "skenario": sc["name"],
                        "model": model_name,
                        "fold": fold_cfg["fold"],
                        "val_year": fold_cfg["val_year"],
                        "n_train": len(train_df),
                        "n_val": len(val_df),
                        **metrics,
                    }
                )

    results_df = pd.DataFrame(fold_records)
    detail_out = report_dir / "cv_fold_details.csv"
    results_df.to_csv(detail_out, index=False)

    summary_df = (
        results_df.groupby(["skenario", "model"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            recall_rendah_mean=("recall_rendah", "mean"),
            accuracy_mean=("accuracy", "mean"),
        )
        .sort_values(["macro_f1_mean", "recall_rendah_mean"], ascending=False)
        .reset_index(drop=True)
    )
    summary_out = report_dir / "cv_summary.csv"
    summary_df.to_csv(summary_out, index=False)

    fig_out = fig_dir / "03_cv_macro_f1_comparison.png"
    plot_cv_comparison(summary_df, fig_out)

    # Simpan konfigurasi eksperimen untuk reproduksibilitas
    config_payload = {
        "phase": "Fase 4-5 (Expanding Window CV 2019-2023)",
        "random_seed": RANDOM_SEED,
        "dataset": str(data_path),
        "locked_test_year": 2024,
        "class_order": CLASS_ORDER,
        "cv_folds": CV_FOLDS,
        "scenarios": scenarios,
    }
    config_out = report_dir / "cv_config.json"
    config_out.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    print("=== RINGKASAN PERBANDINGAN MODEL (RATA-RATA 3 FOLD: VAL 2021, 2022, 2023) ===")
    print(summary_df.round(4).to_string(index=False))

    print("\n=== DETAIL MACRO-F1 PER TAHUN VALIDASI ===")
    piv = results_df.pivot(
        index=["skenario", "model"], columns="val_year", values="macro_f1"
    ).round(4)
    print(piv.to_string())

    print("\n=== ARTEFAK LAPORAN TERSIMPAN ===")
    print(f"- {summary_out}")
    print(f"- {detail_out}")
    print(f"- {config_out}")
    print(f"- {fig_out}")


if __name__ == "__main__":
    main()