"""POST /api/predict/<session_id> — run a live prediction using the
trained model + the exact preprocessing pipeline used during training."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from backend.services import session_service as sess
from backend.services.model_service import predict_from_raw_input
from backend.utils.security import is_valid_session_id

prediction_bp = Blueprint("prediction", __name__)


@prediction_bp.route("/predict/<session_id>", methods=["POST"])
def predict(session_id: str):
    if not is_valid_session_id(session_id) or not sess.session_exists(session_id):
        return jsonify(success=False, error="Session not found."), 404

    status = sess.read_status(session_id)
    if not status or status["stage"] != "completed":
        return jsonify(success=False, error="Analysis not completed yet for this session."), 409

    schema = sess.load_json(session_id, "prediction_schema.json")
    if schema is None:
        return jsonify(success=False, error="Prediction schema not available."), 409

    payload = request.get_json(silent=True) or {}
    features = payload.get("features")
    if not isinstance(features, dict):
        return jsonify(success=False, error="'features' must be an object of column: value."), 400

    missing = [c for c in schema["feature_columns"] if c not in features]
    if missing:
        return (
            jsonify(
                success=False,
                error=f"Missing required feature(s): {missing}",
                required_features=schema["feature_columns"],
            ),
            400,
        )

    try:
        result = predict_from_raw_input(
            session_id=session_id,
            raw_features=features,
            feature_columns=schema["feature_columns"],
            problem_type=schema["problem_type"],
            label_map=schema.get("label_map"),
        )
    except FileNotFoundError as exc:
        return jsonify(success=False, error=str(exc)), 404
    except Exception as exc:  # noqa: BLE001
        return jsonify(success=False, error=f"Prediction failed: {exc}"), 400

    return jsonify(success=True, session_id=session_id, **result), 200


@prediction_bp.route("/predict-schema/<session_id>", methods=["GET"])
def predict_schema(session_id: str):
    """Used by the frontend to dynamically build the prediction form."""
    if not is_valid_session_id(session_id) or not sess.session_exists(session_id):
        return jsonify(success=False, error="Session not found."), 404

    schema = sess.load_json(session_id, "prediction_schema.json")
    if schema is None:
        return jsonify(success=False, error="Prediction schema not available yet."), 409

    return jsonify(success=True, schema=schema), 200
