"""Interactive Streamlit Prototype Dashboard for Digital Payment Fraud Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_DIR / "assets"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

st.set_page_config(
    page_title="Digital Payment Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .verdict-card-high {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 6px solid #dc2626;
        padding: 1.1rem 1.3rem;
        border-radius: 10px;
        color: #7f1d1d;
        margin-bottom: 1rem;
    }
    .verdict-card-low {
        background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%);
        border-left: 6px solid #16a34a;
        padding: 1.1rem 1.3rem;
        border-radius: 10px;
        color: #14532d;
        margin-bottom: 1rem;
    }
    .verdict-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .metric-note {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        color: #1e293b;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data
def load_json_artifact(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_dataset(filename: str) -> pd.DataFrame:
    return pd.read_csv(PROJECT_DIR / filename)


@st.cache_resource
def load_models(models_meta: list[dict[str, Any]]) -> dict[str, Any]:
    loaded = {}
    for item in models_meta:
        loaded[item["key"]] = joblib.load(ARTIFACTS_DIR / item["artifact_file"])
    return loaded


def artifacts_ready() -> bool:
    required = [
        ARTIFACTS_DIR / "metadata.json",
        ARTIFACTS_DIR / "metrics.json",
        ARTIFACTS_DIR / "sample_transactions.json",
    ]
    return all(p.exists() for p in required)


def render_model_comparison_chart(models_meta: list[dict[str, Any]]) -> plt.Figure:
    rows = []
    for m in models_meta:
        for metric_label, key in [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1-Score", "f1_score"),
        ]:
            rows.append(
                {
                    "Model": m["name"],
                    "Metric": metric_label,
                    "Score": m[key],
                }
            )
    plot_df = pd.DataFrame(rows)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    palette = {
        "Accuracy": "#64748b",
        "Precision": "#2563eb",
        "Recall": "#dc2626",
        "F1-Score": "#16a34a",
    }
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette=palette, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_title("Classifier Performance Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(title="Metric", loc="upper right", ncol=4, frameon=True)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def render_confusion_matrix(cm: list[list[int]], model_name: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Normal (0)", "Fraud (1)"],
        yticklabels=["Normal (0)", "Fraud (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("Actual Label", fontweight="bold")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def render_feature_importance_chart(
    importances: list[dict[str, Any]], title: str
) -> plt.Figure:
    imp_df = pd.DataFrame(importances).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    bars = ax.barh(
        imp_df["feature"].str.replace("_", " ").str.title(),
        imp_df["importance"],
        color="#2563eb",
        height=0.6,
    )
    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{width:.3f}",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, max(imp_df["importance"].max() * 1.18, 0.1))
    ax.set_xlabel("Relative Importance")
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def build_risk_signals(tx: dict[str, Any], schema_map: dict[str, dict[str, Any]]) -> list[str]:
    """Generate human-readable transaction risk signals alongside model importances."""
    signals: list[str] = []
    if tx.get("foreign_transaction") == 1:
        signals.append("Foreign transaction flag is active (`foreign_transaction = 1`).")
    if tx.get("location_mismatch") == 1:
        signals.append("Billing/device location mismatch detected (`location_mismatch = 1`).")
    if "device_trust_score" in tx and tx["device_trust_score"] <= 40:
        signals.append(f"Low device trust score (`{tx['device_trust_score']}` <= 40).")
    if "transaction_hour" in tx and (tx["transaction_hour"] <= 5 or tx["transaction_hour"] >= 23):
        signals.append(f"Unusual late-night transaction hour (`{tx['transaction_hour']}:00`).")
    if "velocity_last_24h" in tx and tx["velocity_last_24h"] >= 4:
        signals.append(f"Elevated 24h transaction velocity (`{tx['velocity_last_24h']}` txns).")
    if "amount" in tx and "amount" in schema_map:
        med = schema_map["amount"]["median"]
        if tx["amount"] >= med * 2.5:
            signals.append(
                f"High transaction amount (`{tx['amount']:.2f}` vs dataset median `{med:.2f}`)."
            )
    if not signals:
        signals.append("No elevated rule-based anomalies detected (trust score, flags, and timing look typical).")
    return signals


def init_predictor_state(schema: list[dict[str, Any]]) -> None:
    if "tx_inputs" not in st.session_state:
        defaults: dict[str, Any] = {}
        for feat in schema:
            if feat["kind"] == "categorical":
                defaults[feat["name"]] = feat["default"]
            elif feat["kind"] in {"binary", "int"}:
                defaults[feat["name"]] = int(round(feat["median"]))
            else:
                defaults[feat["name"]] = round(float(feat["median"]), 2)
        st.session_state["tx_inputs"] = defaults
    if "fraud_sample_idx" not in st.session_state:
        st.session_state["fraud_sample_idx"] = 0
    if "normal_sample_idx" not in st.session_state:
        st.session_state["normal_sample_idx"] = 0
    if "loaded_sample_label" not in st.session_state:
        st.session_state["loaded_sample_label"] = None
    if "run_prediction" not in st.session_state:
        st.session_state["run_prediction"] = False


def apply_sample_to_state(
    sample: dict[str, Any],
    schema: list[dict[str, Any]],
    label: str,
) -> None:
    updated: dict[str, Any] = {}
    for feat in schema:
        name = feat["name"]
        val = sample[name]
        if feat["kind"] == "categorical":
            updated[name] = str(val)
        elif feat["kind"] in {"binary", "int"}:
            updated[name] = int(val)
        else:
            updated[name] = round(float(val), 2)
        st.session_state[f"input_{name}"] = updated[name]
    st.session_state["tx_inputs"] = updated
    st.session_state["loaded_sample_label"] = label
    st.session_state["run_prediction"] = True


def main() -> None:
    if not artifacts_ready():
        st.error(
            "Model artifacts not found in `artifacts/`. Please run `python train.py` first."
        )
        st.stop()

    metadata = load_json_artifact(ARTIFACTS_DIR / "metadata.json")
    metrics_data = load_json_artifact(ARTIFACTS_DIR / "metrics.json")
    samples_data = load_json_artifact(ARTIFACTS_DIR / "sample_transactions.json")
    df = load_dataset(metadata["dataset_file"])
    models = load_models(metrics_data["models"])

    schema = metadata["feature_schema"]
    schema_map = {item["name"]: item for item in schema}
    best_key = metrics_data["best_model_key"]
    best_name = metrics_data["best_model_name"]

    with st.sidebar:
        st.title("🛡️ Fraud Detection")
        st.caption("Digital Payment Risk Prototype")
        st.divider()
        st.markdown(f"**Dataset:** `{metadata['dataset_file']}`")
        st.markdown(f"**Target:** `{metadata['target_column']}`")
        st.markdown(
            f"**Train / Test:** {metadata['split_info']['train_rows']:,} / "
            f"{metadata['split_info']['test_rows']:,} (stratified)"
        )
        st.markdown(f"**Recommended Model:** `{best_name}`")
        st.divider()
        st.info(
            "Preprocessing uses `log1p` on skewed numeric features, `RobustScaler`, "
            "and `OneHotEncoder` inside each model pipeline to prevent data leakage."
        )

    st.title("Digital Payment & Transaction Fraud Detection")
    st.caption(
        "End-to-end machine learning workflow comparing 4 classifiers with live risk scoring and batch evaluation."
    )

    tab_overview, tab_models, tab_predictor, tab_batch = st.tabs(
        [
            "📊 Overview & EDA",
            "⚖️ Model Comparison",
            "🔍 Live Fraud Predictor",
            "📁 Batch CSV Test",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Overview & EDA
    # ------------------------------------------------------------------
    with tab_overview:
        cleaning = metadata["cleaning_report"]
        dist = metadata["class_distribution"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Transactions", f"{cleaning['rows_after_cleaning']:,}")
        c2.metric("Model Features", f"{len(metadata['feature_columns'])}")
        c3.metric(
            "Fraud Cases",
            f"{dist['fraud_count']:,}",
            delta=f"{dist['fraud_percentage']}% of total",
            delta_color="inverse",
        )
        c4.metric(
            "Missing / Duplicates Removed",
            f"{cleaning['missing_total_before']} / {cleaning['duplicates_removed']}",
        )

        st.subheader("Dataset Preview")
        st.dataframe(df.head(25), width="stretch", hide_index=True)

        with st.expander("View Feature Summary & Preprocessing Details"):
            st.write("**Numeric Summary Statistics**")
            st.dataframe(
                df.drop(columns=metadata["id_columns_excluded"], errors="ignore")
                .describe()
                .T.round(3),
                width="stretch",
            )
            st.write(
                f"**Excluded ID Columns:** {', '.join(metadata['id_columns_excluded']) or 'None'}"
            )
            st.write(
                f"**Skewed Numeric (log1p + RobustScaler):** "
                f"{', '.join(metadata['feature_groups']['skewed_numeric']) or 'None'}"
            )
            st.write(
                f"**Categorical (OneHotEncoder):** "
                f"{', '.join(metadata['feature_groups']['categorical']) or 'None'}"
            )

        st.subheader("Exploratory Data Analysis (EDA) Charts")
        plots = metadata["eda_plots"]
        col_left, col_right = st.columns(2)
        for idx, plot_info in enumerate(plots):
            img_path = ASSETS_DIR / plot_info["filename"]
            target_col_ui = col_left if idx % 2 == 0 else col_right
            if idx == 2:
                st.markdown("---")
                target_col_ui = st.container()
            with target_col_ui:
                st.markdown(f"**{plot_info['title']}**")
                if img_path.exists():
                    st.image(str(img_path), width="stretch")
                st.caption(plot_info["caption"])

    # ------------------------------------------------------------------
    # TAB 2: Model Comparison
    # ------------------------------------------------------------------
    with tab_models:
        st.subheader("4-Classifier Performance Comparison")
        models_meta = metrics_data["models"]
        comp_df = pd.DataFrame(
            [
                {
                    "Model": m["name"] + (" ⭐ (Recommended)" if m["key"] == best_key else ""),
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1-Score": m["f1_score"],
                    "ROC-AUC": m["roc_auc"],
                }
                for m in models_meta
            ]
        )
        st.dataframe(
            comp_df.style.format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "ROC-AUC": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        st.markdown(
            """
            <div class="metric-note">
                <strong>Why Recall &amp; F1-Score Matter in Fraud Detection:</strong>
                Because fraudulent transactions are rare (~1.5% of data), a model can achieve nearly
                <strong>98.5% Accuracy</strong> while missing almost every fraud case (for example, KNN
                scores 98.70% Accuracy but only 13.33% Recall). <strong>Recall</strong> measures how
                many actual frauds are caught (minimizing costly missed fraud), while
                <strong>F1-Score</strong> balances catching fraud with avoiding excessive false alarms
                for legitimate customers.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("")
        comp_fig = render_model_comparison_chart(models_meta)
        st.pyplot(comp_fig, width="stretch")
        plt.close(comp_fig)

        st.subheader("Inspect Confusion Matrix & Feature Importances")
        name_to_meta = {m["name"]: m for m in models_meta}
        default_idx = next(
            i for i, m in enumerate(models_meta) if m["key"] == best_key
        )
        selected_model_name = st.selectbox(
            "Select a classifier to inspect:",
            options=[m["name"] for m in models_meta],
            index=default_idx,
        )
        selected_meta = name_to_meta[selected_model_name]
        cm = selected_meta["confusion_matrix"]
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

        cm_col, detail_col = st.columns([1.05, 1.15])
        with cm_col:
            cm_fig = render_confusion_matrix(cm, selected_model_name)
            st.pyplot(cm_fig, width="stretch")
            plt.close(cm_fig)

        with detail_col:
            m1, m2 = st.columns(2)
            m1.metric("True Negatives (Normal -> Normal)", f"{tn:,}")
            m2.metric("False Positives (False Alarm)", f"{fp:,}")
            m3, m4 = st.columns(2)
            m3.metric("False Negatives (Missed Fraud)", f"{fn:,}")
            m4.metric("True Positives (Caught Fraud)", f"{tp:,}")

            imp_list = metrics_data["feature_importances"].get(selected_meta["key"])
            if imp_list:
                imp_fig = render_feature_importance_chart(
                    imp_list, f"Feature Importance — {selected_model_name}"
                )
                st.pyplot(imp_fig, width="stretch")
                plt.close(imp_fig)
            else:
                st.info(
                    "K-Nearest Neighbors is distance-based and does not expose native feature importances."
                )

    # ------------------------------------------------------------------
    # TAB 3: Live Fraud Predictor Prototype
    # ------------------------------------------------------------------
    with tab_predictor:
        init_predictor_state(schema)

        st.subheader("Live Transaction Risk Simulator")
        st.write(
            "Load a real held-out test transaction or customize the fields below, then click **Predict Risk**."
        )

        btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1.4])
        with btn_col1:
            if st.button("🚨 Load Sample Fraud Transaction", width="stretch"):
                idx = st.session_state["fraud_sample_idx"] % len(samples_data["fraud_samples"])
                sample = samples_data["fraud_samples"][idx]
                st.session_state["fraud_sample_idx"] += 1
                apply_sample_to_state(sample, schema, f"Test Fraud Sample #{idx + 1}")
        with btn_col2:
            if st.button("✅ Load Sample Normal Transaction", width="stretch"):
                idx = st.session_state["normal_sample_idx"] % len(samples_data["normal_samples"])
                sample = samples_data["normal_samples"][idx]
                st.session_state["normal_sample_idx"] += 1
                apply_sample_to_state(sample, schema, f"Test Normal Sample #{idx + 1}")
        with btn_col3:
            if st.session_state["loaded_sample_label"]:
                st.info(f"Loaded: **{st.session_state['loaded_sample_label']}**")

        st.markdown("#### Transaction Features")
        input_cols = st.columns(4)
        current_values: dict[str, Any] = {}
        for idx, feat in enumerate(schema):
            name = feat["name"]
            label = name.replace("_", " ").title()
            widget_key = f"input_{name}"
            if widget_key not in st.session_state:
                st.session_state[widget_key] = st.session_state["tx_inputs"][name]

            with input_cols[idx % 4]:
                if feat["kind"] == "categorical":
                    current_values[name] = st.selectbox(
                        label,
                        options=feat["categories"],
                        key=widget_key,
                    )
                elif feat["kind"] == "binary":
                    choice = st.selectbox(
                        label,
                        options=[0, 1],
                        format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                        key=widget_key,
                    )
                    current_values[name] = int(choice)
                elif feat["kind"] == "int":
                    current_values[name] = int(
                        st.number_input(
                            label,
                            min_value=int(feat["min"]),
                            max_value=int(feat["max"] * 2),
                            step=1,
                            key=widget_key,
                        )
                    )
                else:
                    current_values[name] = float(
                        st.number_input(
                            label,
                            min_value=0.0,
                            max_value=float(feat["max"] * 5),
                            step=10.0,
                            format="%.2f",
                            key=widget_key,
                        )
                    )

        st.session_state["tx_inputs"] = current_values

        if st.button("⚡ Predict Risk", type="primary"):
            st.session_state["run_prediction"] = True

        if st.session_state["run_prediction"]:
            input_df = pd.DataFrame([current_values])[metadata["feature_columns"]]
            results = []
            for m in metrics_data["models"]:
                pipe = models[m["key"]]
                pred = int(pipe.predict(input_df)[0])
                prob = (
                    float(pipe.predict_proba(input_df)[0, 1])
                    if hasattr(pipe, "predict_proba")
                    else float(pred)
                )
                results.append(
                    {
                        "key": m["key"],
                        "Model": m["name"],
                        "Prediction": "High Risk (Fraud)" if pred == 1 else "Low Risk (Normal)",
                        "pred_int": pred,
                        "Fraud Probability": prob,
                    }
                )

            best_res = next(r for r in results if r["key"] == best_key)
            prob_pct = best_res["Fraud Probability"] * 100
            if best_res["pred_int"] == 1:
                st.markdown(
                    f"""
                    <div class="verdict-card-high">
                        <div class="verdict-title">🚨 Recommended Verdict ({best_name}): HIGH RISK — Potential Fraud</div>
                        <div>Estimated Fraud Probability: <strong>{prob_pct:.1f}%</strong> &bull; Action: Flag for step-up authentication or block.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-card-low">
                        <div class="verdict-title">✅ Recommended Verdict ({best_name}): LOW RISK — Legitimate</div>
                        <div>Estimated Fraud Probability: <strong>{prob_pct:.1f}%</strong> &bull; Action: Approve transaction normally.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("#### All 4 Classifiers — Side-by-Side Predictions")
            pred_cols = st.columns(4)
            for col_ui, res in zip(pred_cols, results):
                with col_ui:
                    badge = "🔴 High Risk" if res["pred_int"] == 1 else "🟢 Low Risk"
                    star = " ⭐" if res["key"] == best_key else ""
                    st.metric(
                        label=f"{res['Model']}{star}",
                        value=badge,
                        delta=f"Fraud Prob: {res['Fraud Probability'] * 100:.1f}%",
                        delta_color="inverse" if res["pred_int"] == 1 else "normal",
                    )
                    st.progress(min(max(res["Fraud Probability"], 0.0), 1.0))

            st.markdown("#### Key Decision Drivers")
            drv_col1, drv_col2 = st.columns([1.05, 1.15])
            with drv_col1:
                st.write("**Transaction-Specific Risk Signals**")
                for sig in build_risk_signals(current_values, schema_map):
                    st.markdown(f"- {sig}")
            with drv_col2:
                best_imp = metrics_data["feature_importances"].get(best_key)
                if best_imp:
                    drv_fig = render_feature_importance_chart(
                        best_imp, f"Global Feature Drivers ({best_name})"
                    )
                    st.pyplot(drv_fig, width="stretch")
                    plt.close(drv_fig)

    # ------------------------------------------------------------------
    # TAB 4: Batch CSV Test
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Transaction CSV Scoring")
        st.write(
            f"Upload a CSV containing the feature columns (`{', '.join(metadata['feature_columns'])}`) "
            "to score multiple transactions at once and download the annotated results."
        )

        sample_batch_path = ARTIFACTS_DIR / "sample_batch_transactions.csv"
        dl_col, model_col = st.columns([1, 1.2])
        with dl_col:
            if sample_batch_path.exists():
                st.download_button(
                    label="⬇️ Download Sample Batch CSV (20 rows)",
                    data=sample_batch_path.read_bytes(),
                    file_name="sample_batch_transactions.csv",
                    mime="text/csv",
                )
        with model_col:
            batch_model_name = st.selectbox(
                "Scoring Model",
                options=[m["name"] for m in metrics_data["models"]],
                index=next(
                    i for i, m in enumerate(metrics_data["models"]) if m["key"] == best_key
                ),
            )

        selected_batch_key = next(
            m["key"] for m in metrics_data["models"] if m["name"] == batch_model_name
        )
        uploaded_file = st.file_uploader("Upload Transactions CSV", type=["csv"])
        use_demo_batch = st.checkbox(
            "Or preview scoring on built-in `sample_batch_transactions.csv`",
            value=uploaded_file is None,
        )

        batch_df: pd.DataFrame | None = None
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
        elif use_demo_batch and sample_batch_path.exists():
            batch_df = pd.read_csv(sample_batch_path)

        if batch_df is not None:
            req_cols = metadata["feature_columns"]
            missing_cols = [c for c in req_cols if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Uploaded CSV is missing required feature columns: {missing_cols}")
            else:
                scorer = models[selected_batch_key]
                preds = scorer.predict(batch_df[req_cols])
                probs = (
                    scorer.predict_proba(batch_df[req_cols])[:, 1]
                    if hasattr(scorer, "predict_proba")
                    else preds.astype(float)
                )

                scored_df = batch_df.copy()
                scored_df["fraud_probability"] = np.round(probs, 4)
                scored_df["predicted_risk"] = np.where(
                    preds == 1, "High Risk (Fraud)", "Low Risk (Normal)"
                )

                high_count = int((preds == 1).sum())
                low_count = int((preds == 0).sum())
                b1, b2, b3 = st.columns(3)
                b1.metric("Rows Scored", f"{len(scored_df):,}")
                b2.metric("High Risk Flagged", f"{high_count:,}")
                b3.metric("Low Risk Cleared", f"{low_count:,}")

                st.dataframe(scored_df, width="stretch", hide_index=True)
                csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Scored Predictions CSV",
                    data=csv_bytes,
                    file_name="scored_fraud_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )


if __name__ == "__main__":
    main()
