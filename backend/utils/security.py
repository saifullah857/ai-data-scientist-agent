"""Security helpers: safe filenames, extension/size validation."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"csv"}


def is_allowed_file(filename: str) -> bool:
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def safe_csv_filename(original_filename: str) -> str:
    """Sanitize a user-supplied filename; never trust it directly."""
    name = secure_filename(original_filename) or "upload.csv"
    if not name.lower().endswith(".csv"):
        name = f"{name}.csv"
    return name


def new_session_id() -> str:
    from datetime import datetime, timezone

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:8]
    return f"session_{ts}_{short}"


def is_valid_session_id(session_id: str) -> bool:
    """Prevent path traversal via crafted session ids."""
    return bool(re.fullmatch(r"session_\d{8}_\d{6}_[a-f0-9]{8}", session_id or ""))
