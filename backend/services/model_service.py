"""Persisting and loading trained models/preprocessors, and running
predictions through the exact pipeline used during training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.services.session_service import output_dir


def save_artifacts(session_id: str, preprocessor: Any, best_model: Any) -> None:
    out = output_dir(session_id)
    joblib.dump(preprocessor, out / "preprocessor.joblib")
    joblib.dump(best_model, out / "best_model.joblib")


def load_artifacts(session_id: str) -> tuple[Any, Any]:
    out = output_dir(session_id)
    preprocessor_path = out / "preprocessor.joblib"
    model_path = out / "best_model.joblib"
    if not preprocessor_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            f"No trained artifacts found for session '{session_id}'. "
            f"Run analysis first."
        )
    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    return preprocessor, model


def predict_from_raw_input(
    session_id: str,
    raw_features: dict[str, Any],
    feature_columns: list[str],
    problem_type: str,
    label_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run a single prediction using the SAME preprocessing pipeline fitted
    during training. Never preprocesses prediction input differently.
    """
    preprocessor, model = load_artifacts(session_id)

    row = {col: raw_features.get(col) for col in feature_columns}
    X = pd.DataFrame([row], columns=feature_columns)

    X_t = preprocessor.transform(X)
    pred = model.predict(X_t)[0]

    result: dict[str, Any] = {}

    if problem_type == "classification" and label_map and "code_to_label" in label_map:
        code_to_label = {int(k): v for k, v in label_map["code_to_label"].items()}
        result["prediction"] = code_to_label.get(int(pred), pred)
    else:
        result["prediction"] = float(pred) if isinstance(pred, (np.floating, np.integer)) else pred

    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_t)[0]
            if problem_type == "classification" and label_map and "code_to_label" in label_map:
                code_to_label = {int(k): v for k, v in label_map["code_to_label"].items()}
                result["probabilities"] = {
                    code_to_label.get(i, str(i)): round(float(p), 4)
                    for i, p in enumerate(proba)
                }
                best_idx = int(np.argmax(proba))
                result["probability"] = round(float(proba[best_idx]), 4)
        except Exception:  # noqa: BLE001
            pass

    return result
