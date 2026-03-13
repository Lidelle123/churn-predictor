"""
Churn Predictor — Streamlit application.
Upload customer data, get churn risk scores and SHAP explanations.
"""

import io
import os
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))
from preprocess import load_data, encode_features, NUMERIC_COLS, CATEGORICAL_COLS

MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/best_model.pkl")
COLS_PATH = os.path.join(os.path.dirname(__file__), "../models/feature_columns.pkl")
DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/telco_churn.csv")

st.set_page_config(page_title="Churn Predictor", layout="wide")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("Model not found. Run: python src/train.py")
        st.stop()
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(COLS_PATH)
    return model, feature_cols


@st.cache_data
def load_default_data():
    return pd.read_csv(DATA_PATH)


def align_columns(df_encoded: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    for col in feature_cols:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    return df_encoded[feature_cols]


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------

with st.sidebar:
    st.title("Churn Predictor")
    st.caption("ML-powered customer churn risk analysis")
    st.divider()
    st.markdown("**Model**")
    if os.path.exists(MODEL_PATH):
        st.success("Model loaded")
    else:
        st.error("Model not trained")
        st.code("python src/train.py")
    st.divider()
    shap_enabled = st.checkbox("Enable SHAP explanations", value=True)
    st.caption("SHAP explains why each customer is at risk. Disable for faster scoring on large datasets.")

# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

model, feature_cols = load_model()

st.header("Churn Risk Analysis")

tab_overview, tab_predict, tab_explain, tab_model = st.tabs(
    ["Dataset Overview", "Predict Churn", "Feature Importance", "Model Comparison"]
)

# ------------------------------------------------------------------
# Tab 1 — Dataset Overview
# ------------------------------------------------------------------

with tab_overview:
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    df = pd.read_csv(io.BytesIO(uploaded.read())) if uploaded else load_default_data()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers", f"{len(df):,}")

    if "churn" in df.columns:
        churn_rate = (df["churn"] == "Yes").mean()
        col2.metric("Churn Rate", f"{churn_rate:.1%}")
        col3.metric("Active", f"{(df['churn'] == 'No').sum():,}")
        col4.metric("Churned", f"{(df['churn'] == 'Yes').sum():,}")
    else:
        col2.metric("Columns", len(df.columns))

    st.divider()

    col_l, col_r = st.columns(2)

    with col_l:
        if "contract_type" in df.columns:
            contract_counts = df["contract_type"].value_counts().reset_index()
            contract_counts.columns = ["contract_type", "count"]
            fig = px.bar(contract_counts, x="contract_type", y="count",
                         title="Customers by Contract Type",
                         color="contract_type",
                         color_discrete_sequence=px.colors.sequential.Blues_r)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    with col_r:
        if "churn" in df.columns and "monthly_charges" in df.columns:
            fig = px.box(df, x="churn", y="monthly_charges",
                         title="Monthly Charges by Churn Status",
                         color="churn",
                         color_discrete_map={"Yes": "#E74C3C", "No": "#1B4F72"})
            st.plotly_chart(fig, use_container_width=True)

    if "churn" in df.columns and "tenure" in df.columns:
        fig = px.histogram(df, x="tenure", color="churn", barmode="overlay",
                           title="Tenure Distribution by Churn",
                           color_discrete_map={"Yes": "#E74C3C", "No": "#1B4F72"},
                           opacity=0.7)
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------
# Tab 2 — Predict Churn
# ------------------------------------------------------------------

with tab_predict:
    uploaded_pred = st.file_uploader("Upload customers to score", type=["csv"], key="pred_upload")
    df_pred = pd.read_csv(io.BytesIO(uploaded_pred.read())) if uploaded_pred else load_default_data()

    if "churn" in df_pred.columns:
        df_pred = df_pred.drop(columns=["churn"])

    df_encoded = encode_features(df_pred.copy())
    X = align_columns(df_encoded, feature_cols)
    proba = model.predict_proba(X)[:, 1]

    df_scored = df_pred.copy()
    df_scored["churn_probability"] = np.round(proba, 4)
    df_scored["risk_level"] = pd.cut(
        proba,
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"],
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("High Risk", int((df_scored["risk_level"] == "High").sum()))
    col2.metric("Medium Risk", int((df_scored["risk_level"] == "Medium").sum()))
    col3.metric("Low Risk", int((df_scored["risk_level"] == "Low").sum()))

    st.divider()

    risk_filter = st.selectbox("Filter by risk level", ["All", "High", "Medium", "Low"])
    display_df = df_scored if risk_filter == "All" else df_scored[df_scored["risk_level"] == risk_filter]

    st.dataframe(
        display_df.sort_values("churn_probability", ascending=False),
        use_container_width=True,
    )

    csv_out = df_scored.sort_values("churn_probability", ascending=False).to_csv(index=False).encode()
    st.download_button("Download scored customers", data=csv_out, file_name="churn_scores.csv", mime="text/csv")

# ------------------------------------------------------------------
# Tab 3 — Feature Importance / SHAP
# ------------------------------------------------------------------

with tab_explain:
    if not shap_enabled:
        st.info("Enable SHAP explanations in the sidebar to use this tab.")
    else:
        try:
            import shap

            df_sample = load_default_data()
            df_enc = encode_features(df_sample.copy())
            if "churn" in df_enc.columns:
                df_enc = df_enc.drop(columns=["churn"])
            X_sample = align_columns(df_enc, feature_cols).head(200)

            with st.spinner("Computing SHAP values..."):
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)

                if isinstance(shap_values, list):
                    sv = shap_values[1]
                else:
                    sv = shap_values

            mean_abs_shap = np.abs(sv).mean(axis=0)
            importance_df = pd.DataFrame({
                "feature": feature_cols,
                "importance": mean_abs_shap,
            }).sort_values("importance", ascending=True).tail(15)

            fig = px.bar(
                importance_df,
                x="importance",
                y="feature",
                orientation="h",
                title="Top 15 Features by Mean |SHAP| Value",
                color="importance",
                color_continuous_scale="Blues",
            )
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

            st.caption("SHAP values measure the average contribution of each feature to the churn prediction across all customers.")

        except Exception as e:
            st.error(f"SHAP computation failed: {e}")
            st.caption("Make sure the model is trained with a tree-based algorithm (Random Forest or XGBoost).")

# ------------------------------------------------------------------
# Tab 4 — Model Comparison
# ------------------------------------------------------------------

with tab_model:
    results_path = os.path.join(os.path.dirname(__file__), "../models/results.json")
    if not os.path.exists(results_path):
        st.info("Train the models first: python src/train.py")
    else:
        import json
        with open(results_path) as f:
            data = json.load(f)

        results = data["results"]
        best = data["best"]

        st.subheader("Model Performance Comparison")
        st.caption(f"Best model selected: **{best}** (highest ROC-AUC)")

        rows = []
        for model_name, metrics in results.items():
            rows.append({
                "Model": model_name.replace("_", " ").title(),
                "Accuracy": metrics["accuracy"],
                "F1 Score": metrics["f1"],
                "ROC-AUC": metrics["roc_auc"],
                "Selected": "Yes" if model_name == best else "",
            })
        results_df = pd.DataFrame(rows)
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        fig = go.Figure()
        metrics_to_plot = ["Accuracy", "F1 Score", "ROC-AUC"]
        for metric in metrics_to_plot:
            fig.add_bar(
                name=metric,
                x=results_df["Model"],
                y=results_df[metric],
            )
        fig.update_layout(barmode="group", yaxis_range=[0, 1], title="Metrics by Model")
        st.plotly_chart(fig, use_container_width=True)
