"""
Orchestrates the full analysis pipeline for a session:

upload (already done) -> profile -> quality checks -> EDA -> preprocess
-> detect problem type -> train -> evaluate -> compare -> select best
-> feature importance -> save artifacts -> AI explanation -> report

Runs in a background thread so the Flask request that triggers it
returns immediately; progress is polled via GET /api/status/<session_id>.
This is intentionally a simple threading-based runner for v1 — the
architecture (a single `run_analysis` entrypoint operating purely off
session_id) is designed to be swapped for a Celery/RQ task with no
changes to the calling code. See README "Future Improvements".
"""

from __future__ import annotations

import logging
import threading
import traceback
from pathlib import Path
from typing import Any

import pandas as pd

from backend.agents.data_scientist_agent import explain_results
from backend.services import session_service as sess
from backend.services.model_service import save_artifacts
from backend.tools.eda import perform_eda
from backend.tools.evaluation import (
    compare_models,
    evaluate_models,
    generate_predictions,
    get_feature_importance,
    select_best_model,
)
from backend.tools.preprocessing import detect_problem_type, preprocess_data
from backend.tools.profiling import detect_data_quality_issues, profile_dataset
from backend.tools.training import select_candidate_models, train_models

logger = logging.getLogger(__name__)


def _csv_path(session_id: str) -> Path:
    return sess.upload_dir(session_id) / "data.csv"


def run_analysis(
    session_id: str,
    target_column: str,
    groq_api_key: str | None,
    problem_type_override: str | None = None,
) -> None:
    """
    The full synchronous pipeline. Intended to be called on a background
    thread by start_analysis_async(); can also be called directly (e.g.
    from tests) for deterministic, synchronous execution.
    """
    try:
        sess.write_status(session_id, "profiling", 10, "Loading and profiling dataset...")
        df = pd.read_csv(_csv_path(session_id))

        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")

        profile = profile_dataset(df)
        sess.save_json(session_id, "dataset_profile.json", profile)

        sess.write_status(session_id, "cleaning", 20, "Checking data quality...")
        quality = detect_data_quality_issues(df)
        sess.save_json(session_id, "data_quality.json", quality)

        sess.write_status(session_id, "eda", 35, "Generating exploratory charts...")
        eda_result = perform_eda(df, sess.charts_dir(session_id), target_column=target_column)
        sess.save_json(session_id, "eda.json", eda_result)

        sess.write_status(session_id, "preprocessing", 50, "Detecting problem type and preprocessing...")
        detection = detect_problem_type(df, target_column)
        problem_type = problem_type_override or detection["problem_type"]

        prep = preprocess_data(df, target_column, problem_type)
        sess.save_json(
            session_id,
            "preprocessing.json",
            {
                "problem_type": problem_type,
                "problem_type_detection": detection,
                "numeric_features": prep["plan"].numeric_features,
                "categorical_features": prep["plan"].categorical_features,
                "dropped_features": prep["plan"].dropped_features,
                "n_train": prep["n_train"],
                "n_test": prep["n_test"],
                "feature_names_after_encoding": prep["feature_names"],
                "label_map": prep["label_map"],
            },
        )

        sess.write_status(session_id, "training", 65, "Training candidate models...")
        candidates = select_candidate_models(problem_type, prep["n_train"], prep["X_train"].shape[1])
        trained = train_models(candidates, prep["X_train"], prep["y_train"])

        sess.write_status(session_id, "evaluating", 80, "Evaluating and comparing models...")
        evald = evaluate_models(trained["trained_models"], prep["X_test"], prep["y_test"], problem_type)
        comparison_table = compare_models(evald, problem_type)
        best_model_name = select_best_model(comparison_table)

        if best_model_name is None:
            raise RuntimeError(
                "All candidate models failed to train. "
                f"Failures: {trained['failures']}"
            )

        best_model = trained["trained_models"][best_model_name]
        feature_importance = get_feature_importance(best_model, prep["feature_names"])

        sess.save_json(
            session_id,
            "model_comparison.json",
            {
                "problem_type": problem_type,
                "comparison_table": comparison_table,
                "best_model": best_model_name,
                "training_failures": trained["failures"],
                "training_time_seconds": trained["training_time_seconds"],
            },
        )
        sess.save_json(session_id, "metrics.json", evald)
        sess.save_json(session_id, "feature_importance.json", feature_importance)

        save_artifacts(session_id, prep["preprocessor"], best_model)
        sess.save_json(
            session_id,
            "prediction_schema.json",
            {
                "feature_columns": prep["raw_X_train_columns"],
                "problem_type": problem_type,
                "label_map": prep["label_map"],
                "column_dtypes": {
                    c: str(df[c].dtype) for c in prep["raw_X_train_columns"]
                },
                "column_sample_values": {
                    c: df[c].dropna().unique().tolist()[:10]
                    if not pd.api.types.is_numeric_dtype(df[c])
                    else None
                    for c in prep["raw_X_train_columns"]
                },
            },
        )

        sess.write_status(session_id, "explaining", 90, "Generating AI explanation...")
        explanation = explain_results(
            groq_api_key,
            context={
                "profile": profile,
                "quality_issues": quality,
                "problem_type": problem_type,
                "problem_type_reason": detection["reason"],
                "comparison_table": comparison_table,
                "best_model": best_model_name,
                "feature_importance": feature_importance,
            },
        )

        report = {
            "session_id": session_id,
            "target_column": target_column,
            "problem_type": problem_type,
            "problem_type_detection": detection,
            "dataset_profile": profile,
            "data_quality": quality,
            "eda_summary": {"n_charts": eda_result["n_charts"]},
            "model_comparison": comparison_table,
            "best_model": best_model_name,
            "feature_importance": feature_importance,
            "ai_explanation": explanation["explanation"],
            "ai_explanation_source": explanation["source"],
            "ai_explanation_error": explanation["error"],
            "training_failures": trained["failures"],
        }
        sess.save_json(session_id, "report.json", report)

        sess.write_status(session_id, "completed", 100, "Analysis complete.")

    except Exception as exc:  # noqa: BLE001
        logger.error("Analysis failed for session %s: %s", session_id, traceback.format_exc())
        sess.write_status(
            session_id,
            stage="failed",
            progress=0,
            message="Analysis failed.",
            error=str(exc),
        )


def start_analysis_async(
    session_id: str,
    target_column: str,
    groq_api_key: str | None,
    problem_type_override: str | None = None,
) -> None:
    """Kick off run_analysis() on a background thread."""
    thread = threading.Thread(
        target=run_analysis,
        args=(session_id, target_column, groq_api_key, problem_type_override),
        daemon=True,
    )
    thread.start()
