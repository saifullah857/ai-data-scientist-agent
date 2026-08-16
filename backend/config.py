"""
Application configuration.

All configurable values are pulled from environment variables so that
nothing (ports, limits, secrets) is hardcoded. See .env.example for the
full list of supported variables.
"""

from __future__ import annotations

import os
from pathlib import Path

# Project root = two levels up from this file (backend/config.py -> project root)
BASE_DIR = Path(__file__).resolve().parent.parent


def _get_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    """Base configuration shared by all environments."""

    BASE_DIR: Path = BASE_DIR

    # --- Flask core ---
    FLASK_ENV: str = os.environ.get("FLASK_ENV", "development")
    DEBUG: bool = _get_bool("FLASK_DEBUG", FLASK_ENV == "development")
    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")

    HOST: str = os.environ.get("FLASK_HOST", "0.0.0.0")
    PORT: int = int(os.environ.get("FLASK_PORT", 5000))

    # --- Streamlit ---
    STREAMLIT_PORT: int = int(os.environ.get("STREAMLIT_PORT", 8501))
    STREAMLIT_URL: str = os.environ.get(
        "STREAMLIT_URL", f"http://localhost:{STREAMLIT_PORT}"
    )

    # --- Uploads ---
    UPLOAD_DIR: Path = Path(os.environ.get("UPLOAD_DIR", BASE_DIR / "uploads"))
    OUTPUT_DIR: Path = Path(os.environ.get("OUTPUT_DIR", BASE_DIR / "outputs"))
    MAX_UPLOAD_MB: int = int(os.environ.get("MAX_UPLOAD_MB", 50))
    MAX_CONTENT_LENGTH: int = MAX_UPLOAD_MB * 1024 * 1024
    ALLOWED_EXTENSIONS: set[str] = {"csv"}

    # --- CORS ---
    CORS_ENABLED: bool = _get_bool("CORS_ENABLED", False)
    CORS_ORIGINS: str = os.environ.get("CORS_ORIGINS", "*")

    # --- Session / job bookkeeping ---
    SESSION_ID_PREFIX: str = "session"

    # --- Groq / Agno ---
    # NOTE: the Groq API key is *never* read from the environment here.
    # It is provided per-request by the user through the web UI and is
    # only ever held in memory for the lifetime of that request/analysis.
    GROQ_MODEL: str = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    @classmethod
    def init_directories(cls) -> None:
        """Ensure required runtime directories exist."""
        cls.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False


class TestingConfig(Config):
    TESTING = True
    DEBUG = True
    UPLOAD_DIR = Config.BASE_DIR / "tests" / "tmp_uploads"
    OUTPUT_DIR = Config.BASE_DIR / "tests" / "tmp_outputs"


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
}


def get_config() -> type[Config]:
    env = os.environ.get("FLASK_ENV", "development")
    return CONFIG_MAP.get(env, DevelopmentConfig)
