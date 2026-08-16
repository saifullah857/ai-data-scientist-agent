"""
Flask application factory for the AI Data Scientist Agent backend.

Run locally with:
    python backend/app.py

or via the WSGI entrypoint:
    flask --app backend.app:create_app run
"""

from __future__ import annotations

import logging
import sys

from flask import Flask, jsonify

from backend.config import get_config


class RedactAPIKeyFilter(logging.Filter):
    """
    Logging filter that redacts anything that looks like it might be an
    API key so that Groq keys can never end up in log output, even by
    accident (e.g. an exception message that echoes a request payload).
    """

    REDACT_MARKERS = ("gsk_", "api_key", "apikey", "groq_api_key")

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = str(record.getMessage()).lower()
        except Exception:
            return True
        if any(marker in msg for marker in self.REDACT_MARKERS):
            record.msg = "[redacted log message: potential API key content]"
            record.args = ()
        return True


def configure_logging(app: Flask) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(RedactAPIKeyFilter())
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s in %(module)s: %(message)s"
    )
    handler.setFormatter(formatter)

    app.logger.handlers = [handler]
    app.logger.setLevel(logging.DEBUG if app.config["DEBUG"] else logging.INFO)


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(404)
    def not_found(_err):
        return jsonify(success=False, error="Not found"), 404

    @app.errorhandler(413)
    def too_large(_err):
        max_mb = app.config["MAX_UPLOAD_MB"]
        return (
            jsonify(
                success=False,
                error=f"File too large. Maximum allowed size is {max_mb} MB.",
            ),
            413,
        )

    @app.errorhandler(500)
    def server_error(err):
        # Never leak internal stack traces to the client, even in errors.
        app.logger.error("Unhandled server error: %s", err)
        if app.config["DEBUG"]:
            raise err
        return jsonify(success=False, error="Internal server error"), 500


def create_app(config_object=None) -> Flask:
    app = Flask(
        __name__,
        template_folder="../frontend/templates",
        static_folder="../frontend/static",
        static_url_path="/static",
    )

    app.config.from_object(config_object or get_config())
    app.config["MAX_CONTENT_LENGTH"] = app.config["MAX_UPLOAD_MB"] * 1024 * 1024

    get_config().init_directories()
    configure_logging(app)
    register_error_handlers(app)

    # --- Optional CORS ---
    if app.config.get("CORS_ENABLED"):
        try:
            from flask_cors import CORS

            CORS(app, origins=app.config.get("CORS_ORIGINS", "*"))
        except ImportError:
            app.logger.warning(
                "CORS_ENABLED is true but flask-cors is not installed; "
                "run `uv pip install flask-cors` to enable it."
            )

    # --- Blueprints ---
    from backend.routes.analysis import analysis_bp
    from backend.routes.main import main_bp
    from backend.routes.prediction import prediction_bp
    from backend.routes.upload import upload_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(upload_bp, url_prefix="/api")
    app.register_blueprint(analysis_bp, url_prefix="/api")
    app.register_blueprint(prediction_bp, url_prefix="/api")

    return app


app = create_app()

if __name__ == "__main__":
    cfg = get_config()
    app.run(host=cfg.HOST, port=cfg.PORT, debug=cfg.DEBUG)
