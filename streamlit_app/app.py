"""
AI Data Scientist Agent — ML Dashboard (Streamlit).

Run separately from Flask:
    streamlit run streamlit_app/app.py --server.port 8501

Reads results for a chosen session_id from the shared outputs/ directory
(populated by the Flask backend's analysis pipeline) and, for live
predictions, calls the same preprocessing+model artifacts directly via
backend.services.model_service — never re-implementing preprocessing
logic in the dashboard.

This dashboard intentionally contains NO hardcoded dataset-specific
values; every value comes from outputs/<session_id>/*.json, so it works
unmodified across different uploaded CSVs.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable so we can reuse backend/ modules
# (session_service, model_service) instead of duplicating logic.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from backend.config import Config
from backend.services import session_service as sess
from backend.services.model_service import predict_from_raw_input

st.set_page_config(
    page_title="AI Data Scientist Agent — Dashboard",
    page_icon="🤖",
    layout="wide",
)

# --- Minimal dark theme polish matching the main Flask UI ---
st.markdown(
    """
    <style>
    .stApp { background-color: #0b0e14; }
    section[data-testid="stSidebar"] { background-color: #131722; }
    </style>
    """,
    unsafe_allow_html=True,
)


def list_sessions() -> list[str]:
    Config.init_directories()
    if not Config.OUTPUT_DIR.exists():
        return []
    sessions = [
        p.name
        for p in Config.OUTPUT_DIR.iterdir()
        if p.is_dir() and p.name.startswith("session_")
    ]
    return sorted(sessions, reverse=True)


def get_query_session_id() -> str | None:
    params = st.query_params
    return params.get("session_id")


# ---------------------------------------------------------------- Sidebar
st.sidebar.title("🤖 AI Data Scientist Agent")
st.sidebar.caption("ML Dashboard")

sessions = list_sessions()
default_session = get_query_session_id()

if not sessions:
    st.sidebar.warning("No analysis sessions found yet.")
    st.title("No analysis sessions available")
    st.write(
        "Upload a dataset and run an analysis from the main app "
        "(the Flask UI) first. Once an analysis completes, it will "
        "appear here for selection."
    )
    st.stop()

if default_session and default_session not in sessions:
    default_session = None

session_id = st.sidebar.selectbox(
    "Analysis session",
    options=sessions,
    index=sessions.index(default_session) if default_session else 0,
)

status = sess.read_status(session_id)
if status:
    st.sidebar.markdown(f"**Stage:** {status['stage']}")
    st.sidebar.progress(min(status.get("progress", 0), 100) / 100)

if not status or status["stage"] != "completed":
    st.title("Analysis not ready yet")
    st.write(
        f"Session `{session_id}` is currently at stage "
        f"**{status['stage'] if status else 'unknown'}**. "
        "Come back once it reaches `completed`, or select a different session."
    )
    if status and status.get("error"):
        st.error(status["error"])
    st.stop()

report = sess.load_json(session_id, "report.json") or {}
profile = sess.load_json(session_id, "dataset_profile.json") or {}
quality = sess.load_json(session_id, "data_quality.json") or {}
eda = sess.load_json(session_id, "eda.json") or {}
preprocessing = sess.load_json(session_id, "preprocessing.json") or {}
model_comparison = sess.load_json(session_id, "model_comparison.json") or {}
metrics = sess.load_json(session_id, "metrics.json") or {}
feature_importance = sess.load_json(session_id, "feature_importance.json") or []
prediction_schema = sess.load_json(session_id, "prediction_schema.json") or {}

problem_type = model_comparison.get("problem_type", "unknown")
best_model_name = model_comparison.get("best_model")

st.sidebar.markdown(f"**Target:** `{report.get('target_column', '?')}`")
st.sidebar.markdown(f"**Problem type:** `{problem_type}`")
st.sidebar.markdown(f"**Best model:** `{best_model_name}`")

# ------------------------------------------------------------------ Tabs
(
    tab_overview,
    tab_quality,
    tab_eda,
    tab_preprocessing,
    tab_models,
    tab_evaluation,
    tab_importance,
    tab_prediction,
    tab_insights,
    tab_report,
) = st.tabs(
    [
        "Overview",
        "Data Quality",
        "EDA",
        "Preprocessing",
        "Models",
        "Evaluation",
        "Feature Importance",
        "Prediction",
        "AI Insights",
        "Report",
    ]
)

# --- Overview ---
with tab_overview:
    st.header("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", profile.get("n_rows", "—"))
    c2.metric("Columns", profile.get("n_columns", "—"))
    c3.metric("Numeric columns", len(profile.get("numerical_columns", [])))
    c4.metric("Categorical columns", len(profile.get("categorical_columns", [])))

    st.subheader("Columns")
    dtypes = profile.get("dtypes", {})
    missing_pct = profile.get("missing_percentage", {})
    unique_vals = profile.get("unique_values", {})
    if dtypes:
        overview_df = pd.DataFrame(
            {
                "column": list(dtypes.keys()),
                "dtype": list(dtypes.values()),
                "missing_%": [missing_pct.get(c, 0) for c in dtypes],
                "unique_values": [unique_vals.get(c, 0) for c in dtypes],
            }
        )
        st.dataframe(overview_df, use_container_width=True, hide_index=True)

    if profile.get("descriptive_statistics"):
        st.subheader("Descriptive statistics (numeric columns)")
        st.dataframe(pd.DataFrame(profile["descriptive_statistics"]), use_container_width=True)

# --- Data Quality ---
with tab_quality:
    st.header("Data Quality Report")
    c1, c2 = st.columns(2)
    c1.metric("Total issues found", quality.get("total_issues", 0))
    c2.metric("Duplicate rows", quality.get("duplicate_rows", 0))

    issues = quality.get("issues", [])
    if issues:
        st.dataframe(pd.DataFrame(issues), use_container_width=True, hide_index=True)
    else:
        st.success("No data quality issues detected.")

    outliers = quality.get("outlier_summary", {})
    if outliers:
        st.subheader("Potential outliers (IQR method, reported not removed)")
        st.dataframe(
            pd.DataFrame(
                {"column": list(outliers.keys()), "outlier_count": list(outliers.values())}
            ),
            use_container_width=True,
            hide_index=True,
        )

# --- EDA ---
with tab_eda:
    st.header("Exploratory Data Analysis")
    charts = eda.get("charts", [])
    if not charts:
        st.info("No charts were generated for this dataset.")
    else:
        charts_path = sess.charts_dir(session_id)
        cols = st.columns(2)
        for i, chart in enumerate(charts):
            img_path = charts_path / chart["file"]
            if img_path.exists():
                with cols[i % 2]:
                    st.image(str(img_path), caption=f"{chart['type']}: {chart.get('column') or 'overview'}")

# --- Preprocessing ---
with tab_preprocessing:
    st.header("Preprocessing Summary")
    st.write(f"**Detected problem type:** `{preprocessing.get('problem_type')}`")
    st.write(preprocessing.get("problem_type_detection", {}).get("reason", ""))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Numeric features")
        st.write(preprocessing.get("numeric_features", []) or "None")
        st.subheader("Dropped features")
        st.write(preprocessing.get("dropped_features", []) or "None")
    with c2:
        st.subheader("Categorical features")
        st.write(preprocessing.get("categorical_features", []) or "None")
        st.subheader("Train / test split")
        st.write(f"Train rows: {preprocessing.get('n_train')}  |  Test rows: {preprocessing.get('n_test')}")

# --- Models ---
with tab_models:
    st.header("Model Training")
    failures = model_comparison.get("training_failures", {})
    timings = model_comparison.get("training_time_seconds", {})

    if timings:
        st.subheader("Training time (seconds)")
        st.dataframe(
            pd.DataFrame({"model": list(timings.keys()), "seconds": list(timings.values())}),
            use_container_width=True,
            hide_index=True,
        )

    if failures:
        st.subheader("Models that failed to train")
        for name, reason in failures.items():
            st.error(f"**{name}**: {reason}")
    else:
        st.success("All candidate models trained successfully.")

# --- Evaluation ---
with tab_evaluation:
    st.header("Model Comparison & Evaluation")
    table = model_comparison.get("comparison_table", [])
    if table:
        df_table = pd.DataFrame(table)
        display_cols = [c for c in df_table.columns if c != "confusion_matrix"]
        st.dataframe(df_table[display_cols], use_container_width=True, hide_index=True)

        primary_metric = "f1" if problem_type == "classification" else "r2"
        if primary_metric in df_table.columns:
            st.subheader(f"Comparison by {primary_metric.upper()}")
            st.bar_chart(df_table.set_index("model")[primary_metric])

        if problem_type == "classification" and best_model_name:
            best_row = next((r for r in table if r["model"] == best_model_name), None)
            if best_row and best_row.get("confusion_matrix"):
                st.subheader(f"Confusion matrix — {best_model_name}")
                cm = pd.DataFrame(best_row["confusion_matrix"])
                st.dataframe(cm, use_container_width=True)
    else:
        st.warning("No models were successfully evaluated.")

# --- Feature Importance ---
with tab_importance:
    st.header("Feature Importance")
    if feature_importance:
        fi_df = pd.DataFrame(feature_importance)
        st.bar_chart(fi_df.set_index("feature")["importance"])
        st.dataframe(fi_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            f"Feature importance is not available for the best model "
            f"(`{best_model_name}`) — this model type does not expose it."
        )

# --- Prediction ---
with tab_prediction:
    st.header("Make a Prediction")
    feature_columns = prediction_schema.get("feature_columns", [])
    dtypes_map = prediction_schema.get("column_dtypes", {})
    sample_values = prediction_schema.get("column_sample_values", {})

    if not feature_columns:
        st.info("Prediction schema not available for this session.")
    else:
        with st.form("prediction_form"):
            inputs: dict = {}
            for col in feature_columns:
                dtype = dtypes_map.get(col, "object")
                options = sample_values.get(col)
                if options:
                    inputs[col] = st.selectbox(col, options=options)
                elif "int" in dtype:
                    inputs[col] = st.number_input(col, step=1, format="%d")
                elif "float" in dtype:
                    inputs[col] = st.number_input(col, format="%.4f")
                else:
                    inputs[col] = st.text_input(col)

            submitted = st.form_submit_button("Predict")

        if submitted:
            try:
                result = predict_from_raw_input(
                    session_id=session_id,
                    raw_features=inputs,
                    feature_columns=feature_columns,
                    problem_type=prediction_schema.get("problem_type", "classification"),
                    label_map=prediction_schema.get("label_map"),
                )
                st.success(f"Prediction: **{result.get('prediction')}**")
                if "probability" in result:
                    st.write(f"Confidence: **{result['probability'] * 100:.1f}%**")
                if "probabilities" in result:
                    st.subheader("Class probabilities")
                    st.bar_chart(pd.Series(result["probabilities"]))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediction failed: {exc}")

# --- AI Insights ---
with tab_insights:
    st.header("AI-Generated Insights")
    explanation = report.get("ai_explanation", "")
    source = report.get("ai_explanation_source")
    error = report.get("ai_explanation_error")

    if source == "fallback":
        st.warning(
            "This is a template-based summary, not an AI-generated explanation. "
            + (error or "")
        )
    st.markdown(explanation or "No explanation available.")

# --- Report ---
with tab_report:
    st.header("Full Report")
    st.json(report)
    st.download_button(
        "Download report.json",
        data=str(report),
        file_name=f"{session_id}_report.json",
        mime="application/json",
    )
