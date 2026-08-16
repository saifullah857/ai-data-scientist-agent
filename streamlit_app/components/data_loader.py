"""
Data loading helpers for the Streamlit ML dashboard.

Reuses the same SessionService/ModelService used by the Flask backend so
the dashboard reads exactly the artifacts the analysis pipeline wrote —
no duplicated logic, no re-deriving results.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow importing the `backend` package when Streamlit is launched from
# the project root (streamlit run streamlit_app/app.py).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import get_config  # noqa: E402
from backend.services.model_service import ModelService  # noqa: E402
from backend.services.session_service import SessionService  # noqa: E402

_config = get_config()


def get_session_service() -> SessionService:
    return SessionService(upload_dir=_config.UPLOAD_DIR, output_dir=_config.OUTPUT_DIR)


def get_model_service() -> ModelService:
    return ModelService(upload_dir=_config.UPLOAD_DIR, output_dir=_config.OUTPUT_DIR)


def list_available_sessions() -> list[str]:
    """List session IDs that have at least a status file, most recent first."""
    output_dir = Path(_config.OUTPUT_DIR)
    if not output_dir.exists():
        return []
    sessions = [
        p.name for p in output_dir.iterdir() if p.is_dir() and (p / "status.json").exists()
    ]
    return sorted(sessions, reverse=True)


def load_session_data(session_id: str) -> dict:
    """Load every JSON artifact for a session into one dict, keyed by artifact name."""
    sessions = get_session_service()
    keys = [
        "status",
        "dataset_profile",
        "data_quality",
        "outliers",
        "cleaning_report",
        "problem_type",
        "eda",
        "preprocessing",
        "metrics",
        "model_comparison",
        "best_model",
        "training_failures",
        "feature_importance",
        "feature_schema",
        "ai_explanation",
        "report",
    ]
    return {key: sessions.read_json(session_id, key) for key in keys}
