"""Shared pytest fixtures. Uses isolated tests/tmp_uploads and
tests/tmp_outputs directories (see backend.config.TestingConfig) so
tests never touch real uploads/outputs."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from backend.app import create_app
from backend.config import TestingConfig

SAMPLE_DIR = Path(__file__).parent / "sample_data"


@pytest.fixture()
def app():
    app = create_app(TestingConfig)
    yield app
    # Clean up isolated test dirs after each test
    shutil.rmtree(TestingConfig.UPLOAD_DIR, ignore_errors=True)
    shutil.rmtree(TestingConfig.OUTPUT_DIR, ignore_errors=True)


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def classification_csv_bytes() -> bytes:
    return (SAMPLE_DIR / "classification_churn.csv").read_bytes()


@pytest.fixture()
def regression_csv_bytes() -> bytes:
    return (SAMPLE_DIR / "regression_salary.csv").read_bytes()


@pytest.fixture()
def classification_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_DIR / "classification_churn.csv")


@pytest.fixture()
def regression_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_DIR / "regression_salary.csv")
