"""File upload validation helpers."""

from __future__ import annotations

from werkzeug.datastructures import FileStorage


def is_allowed_extension(filename: str, allowed: set[str]) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in allowed


def validate_upload_file(file: FileStorage | None, allowed_extensions: set[str]) -> str | None:
    """Return an error message if the upload is invalid, else None.

    This is a first line of defense before the file even touches disk.
    Content-level validation (corrupted CSV, encoding) happens later in
    inspect_dataset() once the file is actually parsed.
    """
    if file is None or file.filename == "":
        return "No file was provided."

    if not is_allowed_extension(file.filename, allowed_extensions):
        return "Only .csv files are allowed."

    # Best-effort MIME check; browsers/clients are inconsistent here so
    # this is advisory rather than a hard gate.
    if file.mimetype and file.mimetype not in (
        "text/csv",
        "application/vnd.ms-excel",
        "application/octet-stream",
        "text/plain",
    ):
        return f"Unexpected content type: {file.mimetype}. Please upload a CSV file."

    return None
