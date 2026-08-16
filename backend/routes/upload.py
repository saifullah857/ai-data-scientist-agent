"""POST /api/upload — CSV upload, validation, and session creation."""

from __future__ import annotations

import pandas as pd
from flask import Blueprint, current_app, jsonify, request

from backend.services import session_service as sess
from backend.utils.security import is_allowed_file, safe_csv_filename

upload_bp = Blueprint("upload", __name__)


@upload_bp.route("/upload", methods=["POST"])
def upload_csv():
    if "file" not in request.files:
        return jsonify(success=False, error="No file part in the request."), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify(success=False, error="No file selected."), 400

    if not is_allowed_file(file.filename):
        return jsonify(success=False, error="Only .csv files are allowed."), 400

    session_id = sess.create_session()
    filename = safe_csv_filename(file.filename)
    dest_path = sess.upload_dir(session_id) / "data.csv"

    try:
        file.save(dest_path)
    except Exception as exc:  # noqa: BLE001
        current_app.logger.error("Failed to save upload: %s", exc)
        return jsonify(success=False, error="Failed to save uploaded file."), 500

    if dest_path.stat().st_size == 0:
        dest_path.unlink(missing_ok=True)
        return jsonify(success=False, error="Uploaded file is empty."), 400

    try:
        df = pd.read_csv(dest_path, nrows=500)
    except pd.errors.EmptyDataError:
        return jsonify(success=False, error="CSV file has no data."), 400
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        return (
            jsonify(
                success=False,
                error=f"Could not parse CSV file (corrupted or bad encoding): {exc}",
            ),
            400,
        )
    except Exception as exc:  # noqa: BLE001
        current_app.logger.error("Unexpected error reading CSV: %s", exc)
        return jsonify(success=False, error="Could not read the uploaded CSV file."), 400

    if df.shape[1] < 2:
        return (
            jsonify(
                success=False,
                error="CSV must have at least 2 columns (features + target).",
            ),
            400,
        )

    sess.init_status(session_id)

    return jsonify(
        success=True,
        session_id=session_id,
        original_filename=filename,
        columns=list(df.columns),
        n_columns=int(df.shape[1]),
        preview=df.head(5).to_dict(orient="records"),
        message="File uploaded successfully.",
    ), 201
