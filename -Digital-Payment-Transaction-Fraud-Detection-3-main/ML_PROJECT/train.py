"""End-to-end EDA, preprocessing, model training, and artifact generation for Fraud Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_DIR / "assets"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

MAX_ROWS_FOR_TRAINING = 50_000
RANDOM_STATE = 42
COMMON_TARGET_NAMES = ["is_fraud", "class", "fraud", "target", "label", "is_frauds"]
ID_COLUMN_CANDIDATES = {"transaction_id", "id", "tx_id", "trans_id", "record_id"}


def detect_csv_file(directory: Path) -> Path:
    """Auto-detect the dataset CSV file in the project directory."""
    csv_files = sorted(directory.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {directory}")
    preferred = [p for p in csv_files if "fraud" in p.name.lower()]
    return preferred[0] if preferred else csv_files[0]


def detect_target_column(df: pd.DataFrame) -> str:
    """Detect the binary fraud target column in the dataset."""
    lower_map = {col.lower(): col for col in df.columns}
    for candidate in COMMON_TARGET_NAMES:
        if candidate in lower_map:
            return lower_map[candidate]

    for col in reversed(df.columns):
        unique_vals = set(df[col].dropna().unique())
        if unique_vals.issubset({0, 1}) and len(unique_vals) == 2:
            return col

    raise ValueError(
        "Could not automatically detect binary target column. "
        f"Available columns: {list(df.columns)}"
    )


def detect_id_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    """Identify ID-like columns that should not be used as model features."""
    id_cols: list[str] = []
    for col in df.columns:
        if col == target_col:
            continue
        col_lower = col.lower()
        if col_lower in ID_COLUMN_CANDIDATES or (
            col_lower.endswith("_id") and df[col].nunique(dropna=True) == len(df)
        ):
            id_cols.append(col)
    return id_cols


def clean_dataset(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect and clean missing values, duplicates, and target formatting."""
    initial_rows, initial_cols = df.shape
    missing_before = {col: int(cnt) for col, cnt in df.isnull().sum().items()}
    duplicates_before = int(df.duplicated().sum())

    cleaned = df.drop_duplicates().copy()
    cleaned = cleaned.dropna(subset=[target_col])
    cleaned[target_col] = cleaned[target_col].astype(int)

    for col in cleaned.columns:
        if col == target_col:
            continue
        if cleaned[col].isnull().any():
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())
            else:
                mode_series = cleaned[col].mode(dropna=True)
                fill_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)

    sampled = False
    if len(cleaned) > MAX_ROWS_FOR_TRAINING:
        cleaned, _ = train_test_split(
            cleaned,
            train_size=MAX_ROWS_FOR_TRAINING,
            stratify=cleaned[target_col],
            random_state=RANDOM_STATE,
        )
        cleaned = cleaned.reset_index(drop=True)
        sampled = True

    report = {
        "initial_rows": int(initial_rows),
        "initial_cols": int(initial_cols),
        "rows_after_cleaning": int(len(cleaned)),
        "duplicates_removed": duplicates_before,
        "missing_values_before": missing_before,
        "missing_total_before": int(sum(missing_before.values())),
        "stratified_sampled": sampled,
    }
    return cleaned, report


def generate_eda_plots(
    df: pd.DataFrame,
    target_col: str,
    id_cols: list[str],
    assets_dir: Path,
) -> list[dict[str, str]]:
    """Generate and save EDA plots into assets_dir."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plot_records: list[dict[str, str]] = []

    # 1. Class Imbalance Chart
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    counts = df[target_col].value_counts().sort_index()
    labels = ["Normal (0)", "Fraud (1)"]
    colors = ["#2563EB", "#DC2626"]
    bars = ax.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=colors, width=0.55)
    total = len(df)
    for bar in bars:
        height = bar.get_height()
        pct = (height / total) * 100
        ax.annotate(
            f"{int(height):,}\n({pct:.2f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Transaction Class Distribution (Imbalance)", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Number of Transactions")
    ax.set_ylim(0, max(counts.values) * 1.18)
    sns.despine(ax=ax)
    fig.tight_layout()
    imbalance_path = assets_dir / "class_imbalance.png"
    fig.savefig(imbalance_path, dpi=150)
    plt.close(fig)
    plot_records.append(
        {
            "filename": imbalance_path.name,
            "title": "Class Imbalance Distribution",
            "caption": (
                f"Fraudulent transactions account for {counts.get(1, 0):,} of {total:,} records "
                f"({(counts.get(1, 0) / total) * 100:.2f}%), highlighting strong class imbalance."
            ),
        }
    )

    # 2. Amount & Key Risk Feature Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    amount_col = "amount" if "amount" in df.columns else df.select_dtypes(include=[np.number]).columns[0]
    plot_df = df.copy()
    plot_df["ClassLabel"] = plot_df[target_col].map({0: "Normal (0)", 1: "Fraud (1)"})

    sns.histplot(
        data=plot_df,
        x=amount_col,
        hue="ClassLabel",
        bins=35,
        stat="density",
        common_norm=False,
        palette={"Normal (0)": "#2563EB", "Fraud (1)": "#DC2626"},
        alpha=0.45,
        ax=axes[0],
    )
    axes[0].set_title(f"{amount_col.replace('_', ' ').title()} Density by Class", fontsize=12, fontweight="bold")
    axes[0].set_xlabel(amount_col.replace("_", " ").title())
    axes[0].set_ylabel("Density")

    secondary_col = (
        "device_trust_score"
        if "device_trust_score" in df.columns
        else amount_col
    )
    sns.boxplot(
        data=plot_df,
        x="ClassLabel",
        y=secondary_col,
        hue="ClassLabel",
        palette={"Normal (0)": "#2563EB", "Fraud (1)": "#DC2626"},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title(
        f"{secondary_col.replace('_', ' ').title()} by Fraud Status",
        fontsize=12,
        fontweight="bold",
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel(secondary_col.replace("_", " ").title())
    sns.despine(fig=fig)
    fig.tight_layout()
    dist_path = assets_dir / "feature_distribution.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    plot_records.append(
        {
            "filename": dist_path.name,
            "title": "Transaction Amount & Device Trust Distributions",
            "caption": (
                "Transaction amounts are right-skewed (handled via log1p + RobustScaler), while "
                "fraudulent transactions concentrate at lower device trust scores."
            ),
        }
    )

    # 3. Correlation Heatmap
    numeric_cols = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col not in id_cols
    ]
    corr_matrix = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    heatmap_path = assets_dir / "correlation_heatmap.png"
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)
    plot_records.append(
        {
            "filename": heatmap_path.name,
            "title": "Numeric Feature Correlation Heatmap",
            "caption": (
                "Correlation matrix across numeric predictors and the fraud target, revealing "
                "risk relationships with foreign transactions, location mismatches, velocity, and device trust."
            ),
        }
    )

    return plot_records


def build_preprocessor(X_train: pd.DataFrame) -> tuple[ColumnTransformer, dict[str, list[str]]]:
    """Create a leak-free ColumnTransformer handling skewed numeric features and categoricals."""
    categorical_cols = X_train.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    numeric_cols = [col for col in X_train.columns if col not in categorical_cols]

    skewed_cols: list[str] = []
    regular_numeric_cols: list[str] = []
    for col in numeric_cols:
        series = X_train[col].dropna()
        is_binary = set(series.unique()).issubset({0, 1})
        if not is_binary and series.min() >= 0 and abs(float(series.skew())) > 0.75:
            skewed_cols.append(col)
        else:
            regular_numeric_cols.append(col)

    transformers = []
    if skewed_cols:
        skewed_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scaler", RobustScaler()),
            ]
        )
        transformers.append(("skewed_num", skewed_pipe, skewed_cols))

    if regular_numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]
        )
        transformers.append(("regular_num", num_pipe, regular_numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    feature_groups = {
        "skewed_numeric": skewed_cols,
        "regular_numeric": regular_numeric_cols,
        "categorical": categorical_cols,
    }
    return preprocessor, feature_groups


def aggregate_feature_importances(
    feature_names: np.ndarray,
    raw_importances: np.ndarray,
    original_columns: list[str],
) -> list[dict[str, float | str]]:
    """Aggregate transformed feature importances back to original input feature names."""
    totals = {col: 0.0 for col in original_columns}
    for transformed_name, imp in zip(feature_names, raw_importances):
        base_name = transformed_name.split("__", 1)[-1]
        matched = None
        for col in sorted(original_columns, key=len, reverse=True):
            if base_name == col or base_name.startswith(f"{col}_"):
                matched = col
                break
        if matched is not None:
            totals[matched] += float(imp)

    total_sum = sum(totals.values())
    if total_sum > 0:
        totals = {k: v / total_sum for k, v in totals.items()}

    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)
    return [{"feature": k, "importance": round(float(v), 4)} for k, v in ranked]


def get_model_definitions() -> dict[str, tuple[str, Any]]:
    """Return the 4 required classifiers with balanced/imbalance-aware settings."""
    return {
        "logistic_regression": (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        ),
        "decision_tree": (
            "Decision Tree",
            DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        "knn": (
            "K-Nearest Neighbors (KNN)",
            KNeighborsClassifier(n_neighbors=7, weights="distance"),
        ),
        "random_forest": (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    }


def extract_feature_schema(X: pd.DataFrame) -> list[dict[str, Any]]:
    """Capture feature types, ranges, medians, and categories for UI controls."""
    schema: list[dict[str, Any]] = []
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            unique_vals = set(X[col].dropna().unique())
            is_binary = unique_vals.issubset({0, 1})
            is_integer = pd.api.types.is_integer_dtype(X[col])
            schema.append(
                {
                    "name": col,
                    "kind": "binary" if is_binary else ("int" if is_integer else "float"),
                    "min": float(X[col].min()),
                    "max": float(X[col].max()),
                    "median": float(X[col].median()),
                    "mean": float(X[col].mean()),
                }
            )
        else:
            categories = sorted(X[col].dropna().astype(str).unique().tolist())
            schema.append(
                {
                    "name": col,
                    "kind": "categorical",
                    "categories": categories,
                    "default": str(X[col].mode().iloc[0]),
                }
            )
    return schema


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = detect_csv_file(PROJECT_DIR)
    print(f"[INFO] Detected dataset: {csv_path.name}")

    raw_df = pd.read_csv(csv_path)
    target_col = detect_target_column(raw_df)
    id_cols = detect_id_columns(raw_df, target_col)

    print(f"[INFO] Target column: '{target_col}' | ID columns excluded from features: {id_cols}")
    print(f"[INFO] Raw shape: {raw_df.shape}")
    print(f"[INFO] Column types:\n{raw_df.dtypes.to_string()}")
    print(f"[INFO] Missing values:\n{raw_df.isnull().sum().to_string()}")
    print(f"[INFO] Duplicate rows: {raw_df.duplicated().sum()}")

    df, cleaning_report = clean_dataset(raw_df, target_col)
    class_counts = df[target_col].value_counts().sort_index()
    print(f"[INFO] Cleaned shape: {df.shape}")
    print(f"[INFO] Class distribution:\n{class_counts.to_string()}")

    eda_plots = generate_eda_plots(df, target_col, id_cols, ASSETS_DIR)
    print(f"[INFO] Saved {len(eda_plots)} EDA plots to {ASSETS_DIR}")

    feature_cols = [col for col in df.columns if col not in id_cols + [target_col]]
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(
        f"[INFO] Train shape: {X_train.shape} (fraud rate: {y_train.mean() * 100:.2f}%) | "
        f"Test shape: {X_test.shape} (fraud rate: {y_test.mean() * 100:.2f}%)"
    )

    models_spec = get_model_definitions()
    metrics_list: list[dict[str, Any]] = []
    feature_importances_by_model: dict[str, list[dict[str, float | str]]] = {}

    for model_key, (display_name, estimator) in models_spec.items():
        preprocessor, feature_groups = build_preprocessor(X_train)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = (
            pipeline.predict_proba(X_test)[:, 1]
            if hasattr(pipeline, "predict_proba")
            else None
        )

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob)) if y_prob is not None else None
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

        model_artifact_path = ARTIFACTS_DIR / f"{model_key}.joblib"
        joblib.dump(pipeline, model_artifact_path)

        transformed_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        clf = pipeline.named_steps["classifier"]
        if hasattr(clf, "feature_importances_"):
            feature_importances_by_model[model_key] = aggregate_feature_importances(
                transformed_names, clf.feature_importances_, feature_cols
            )
        elif hasattr(clf, "coef_"):
            feature_importances_by_model[model_key] = aggregate_feature_importances(
                transformed_names, np.abs(clf.coef_[0]), feature_cols
            )

        record = {
            "key": model_key,
            "name": display_name,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
            "confusion_matrix": cm,
            "artifact_file": model_artifact_path.name,
        }
        metrics_list.append(record)
        print(
            f"[MODEL] {display_name:<26} | Acc={acc:.4f} | Prec={prec:.4f} | "
            f"Rec={rec:.4f} | F1={f1:.4f} | AUC={roc_auc:.4f}"
        )

    best_model = max(
        metrics_list,
        key=lambda m: (m["f1_score"], m["recall"], m["roc_auc"] or 0.0),
    )
    print(f"[INFO] Recommended best model: {best_model['name']} (F1={best_model['f1_score']:.4f})")

    # Save sample normal and fraud test rows for the live prototype,
    # ordered so the first sample clicked is clearly representative of each class.
    best_pipe = joblib.load(ARTIFACTS_DIR / best_model["artifact_file"])
    test_combined = X_test.copy()
    test_combined[target_col] = y_test.values
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_combined["_best_prob"] = test_probs

    fraud_samples = (
        test_combined[test_combined[target_col] == 1]
        .sort_values("_best_prob", ascending=False)
        .drop(columns=["_best_prob"])
        .head(5)
        .to_dict(orient="records")
    )
    normal_samples = (
        test_combined[test_combined[target_col] == 0]
        .sort_values("_best_prob", ascending=True)
        .drop(columns=["_best_prob"])
        .head(5)
        .to_dict(orient="records")
    )

    with open(ARTIFACTS_DIR / "sample_transactions.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "fraud_samples": fraud_samples,
                "normal_samples": normal_samples,
            },
            f,
            indent=2,
        )

    # Also save a small sample CSV for quick batch testing
    batch_demo = pd.concat(
        [
            test_combined[test_combined[target_col] == 1].head(5),
            test_combined[test_combined[target_col] == 0].head(15),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=RANDOM_STATE)
    batch_demo.drop(columns=[target_col]).to_csv(
        ARTIFACTS_DIR / "sample_batch_transactions.csv", index=False
    )

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "models": metrics_list,
                "best_model_key": best_model["key"],
                "best_model_name": best_model["name"],
                "feature_importances": feature_importances_by_model,
            },
            f,
            indent=2,
        )

    # Capture final preprocessor feature groups from a sample fit call on train
    _, feature_groups = build_preprocessor(X_train)
    metadata = {
        "dataset_file": csv_path.name,
        "target_column": target_col,
        "id_columns_excluded": id_cols,
        "feature_columns": feature_cols,
        "feature_groups": feature_groups,
        "feature_schema": extract_feature_schema(X),
        "cleaning_report": cleaning_report,
        "class_distribution": {
            "normal_count": int(class_counts.get(0, 0)),
            "fraud_count": int(class_counts.get(1, 0)),
            "fraud_percentage": round(float(y.mean() * 100), 2),
        },
        "split_info": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_fraud_count": int(y_train.sum()),
            "test_fraud_count": int(y_test.sum()),
        },
        "eda_plots": eda_plots,
    }
    with open(ARTIFACTS_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[DONE] Saved all models and JSON artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
