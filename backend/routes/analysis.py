"""
Analysis endpoints:
POST /api/analyze
GET  /api/status/<session_id>
GET  /api/results/<session_id>
GET  /api/report/<session_id>
GET  /api/dashboard/<session_id>
"""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from backend.services import session_service as sess
from backend.services.analysis_service import start_analysis_async
from backend.utils.security import is_valid_session_id

analysis_bp = Blueprint("analysis", __name__)

VALID_PROBLEM_TYPES = {"classification", "regression"}


@analysis_bp.route("/analyze", methods=["POST"])
def start_analysis():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    target_column = data.get("target_column")
    groq_api_key = data.get("groq_api_key")  # used in-memory only, never persisted
    problem_type_override = data.get("problem_type_override")

    if not session_id or not is_valid_session_id(session_id):
        return jsonify(success=False, error="Missing or invalid session_id."), 400

    if not sess.session_exists(session_id):
        return jsonify(success=False, error="Session not found."), 404

    if not target_column:
        return jsonify(success=False, error="target_column is required."), 400

    if problem_type_override and problem_type_override not in VALID_PROBLEM_TYPES:
        return (
            jsonify(
                success=False,
                error=f"problem_type_override must be one of {sorted(VALID_PROBLEM_TYPES)}.",
            ),
            400,
        )

    csv_path = sess.upload_dir(session_id) / "data.csv"
    if not csv_path.exists():
        return jsonify(success=False, error="Uploaded dataset not found for this session."), 404

    current_status = sess.read_status(session_id)
    if current_status and current_status["stage"] not in ("uploaded", "completed", "failed"):
        return (
            jsonify(success=False, error="Analysis is already running for this session."),
            409,
        )

    start_analysis_async(session_id, target_column, groq_api_key, problem_type_override)

    return jsonify(
        success=True,
        session_id=session_id,
        message="Analysis started.",
    ), 202


@analysis_bp.route("/status/<session_id>", methods=["GET"])
def get_status(session_id: str):
    if not is_valid_session_id(session_id) or not sess.session_exists(session_id):
        return jsonify(success=False, error="Session not found."), 404

    status = sess.read_status(session_id)
    if status is None:
        return jsonify(success=False, error="No status available for this session."), 404

    return jsonify(success=True, **status), 200


@analysis_bp.route("/results/<session_id>", methods=["GET"])
def get_results(session_id: str):
    if not is_valid_session_id(session_id) or not sess.session_exists(session_id):
        return jsonify(success=False, error="Session not found."), 404

    status = sess.read_status(session_id)
    if not status or status["stage"] != "completed":
        return (
            jsonify(
                success=False,
                error="Analysis not completed yet.",
                stage=status["stage"] if status else "unknown",
            ),
            409,
        )

    results = {
        "dataset_profile": sess.load_json(session_id, "dataset_profile.json"),
        "data_quality": sess.load_json(session_id, "data_quality.json"),
        "eda": sess.load_json(session_id, "eda.json"),
        "preprocessing": sess.load_json(session_id, "preprocessing.json"),
        "model_comparison": sess.load_json(session_id, "model_comparison.json"),
        "metrics": sess.load_json(session_id, "metrics.json"),
        "feature_importance": sess.load_json(session_id, "feature_importance.json"),
    }
    return jsonify(success=True, session_id=session_id, results=results), 200


@analysis_bp.route("/report/<session_id>", methods=["GET"])
def get_report(session_id: str):
    if not is_valid_session_id(session_id) or not sess.session_exists(session_id):
        return jsonify(success=False, error="Session not found."), 404

    report = sess.load_json(session_id, "report.json")
    if report is None:
        return jsonify(success=False, error="Report not available yet."), 409

    return jsonify(success=True, report=report), 200


@analysis_bp.route("/dashboard/<session_id>", methods=["GET"])
def get_dashboard_url(session_id: str):
    if not is_valid_session_id(session_id) or not sess.session_exists(session_id):
        return jsonify(success=False, error="Session not found."), 404

    streamlit_url = current_app.config["STREAMLIT_URL"]
    return jsonify(
        success=True,
        session_id=session_id,
        dashboard_url=f"{streamlit_url}/?session_id={session_id}",
    ), 200
