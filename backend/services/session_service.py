"""
Session/job management.

Each analysis gets its own session_id and its own directory under
outputs/<session_id>/ so concurrent analyses never collide. Status is
tracked in a small status.json file, which acts as a stand-in for a
proper job queue (Celery/RQ + Redis) — see README "Future Improvements".
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import Config
from backend.utils.security import new_session_id

_LOCK = threading.Lock()

PIPELINE_STAGES = [
    "uploaded",
    "profiling",
    "cleaning",
    "eda",
    "preprocessing",
    "training",
    "evaluating",
    "explaining",
    "completed",
]


def upload_dir(session_id: str) -> Path:
    return Config.UPLOAD_DIR / session_id


def output_dir(session_id: str) -> Path:
    return Config.OUTPUT_DIR / session_id


def charts_dir(session_id: str) -> Path:
    d = output_dir(session_id) / "charts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def create_session() -> str:
    session_id = new_session_id()
    upload_dir(session_id).mkdir(parents=True, exist_ok=True)
    output_dir(session_id).mkdir(parents=True, exist_ok=True)
    charts_dir(session_id)
    return session_id


def status_path(session_id: str) -> Path:
    return output_dir(session_id) / "status.json"


def init_status(session_id: str) -> None:
    write_status(session_id, stage="uploaded", progress=5, message="File uploaded.")


def write_status(
    session_id: str,
    stage: str,
    progress: int,
    message: str = "",
    error: str | None = None,
) -> None:
    payload = {
        "session_id": session_id,
        "stage": stage,
        "progress": progress,
        "message": message,
        "error": error,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    with _LOCK:
        status_path(session_id).write_text(json.dumps(payload, indent=2))


def read_status(session_id: str) -> dict[str, Any] | None:
    p = status_path(session_id)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def save_json(session_id: str, filename: str, data: Any) -> Path:
    path = output_dir(session_id) / filename
    path.write_text(json.dumps(data, indent=2, default=str))
    return path


def load_json(session_id: str, filename: str) -> Any | None:
    path = output_dir(session_id) / filename
    if not path.exists():
        return None
    return json.loads(path.read_text())


def session_exists(session_id: str) -> bool:
    return output_dir(session_id).exists()
