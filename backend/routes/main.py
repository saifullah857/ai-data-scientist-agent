"""
Main (non-API) routes: landing page, results page, dashboard redirect.

Upload / analysis / prediction API endpoints live in their own blueprints
(upload.py, analysis.py, prediction.py) added in later phases.
"""

from __future__ import annotations

from flask import Blueprint, current_app, render_template

main_bp = Blueprint(
    "main",
    __name__,
    template_folder="../../frontend/templates",
    static_folder="../../frontend/static",
)


@main_bp.route("/")
def index():
    """Landing page: CSV upload + Groq API key + target column selection."""
    return render_template(
        "index.html",
        max_upload_mb=current_app.config["MAX_UPLOAD_MB"],
        streamlit_url=current_app.config["STREAMLIT_URL"],
    )


@main_bp.route("/health")
def health():
    """Simple liveness check used by Docker/monitoring."""
    return {"status": "ok", "service": "ai-data-scientist-flask"}, 200
