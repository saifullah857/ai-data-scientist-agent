"""Compile the final structured report.json for a session."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def generate_report(session_id: str, session_results: dict[str, Any], ai_explanation: dict[str, Any]) -> dict[str, Any]:
    """Assemble the final downloadable report for a completed session."""
    return {
        "session_id": session_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_profile": session_results.get("profile"),
        "data_quality": session_results.get("data_quality"),
        "eda_summary": session_results.get("eda"),
        "problem_type": session_results.get("problem_type"),
        "preprocessing": session_results.get("preprocessing"),
        "model_comparison": session_results.get("comparison"),
        "best_model": session_results.get("best_model"),
        "feature_importance": session_results.get("feature_importance"),
        "training_failures": session_results.get("training_failures"),
        "ai_explanation": ai_explanation.get("text"),
        "ai_explanation_available": ai_explanation.get("success", False),
        "ai_explanation_error": ai_explanation.get("error"),
    }
