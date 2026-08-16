"""
Full API integration test: upload -> analyze (run synchronously for
test determinism) -> results -> report -> predict.

We call backend.services.analysis_service.run_analysis() directly
(synchronously) rather than going through the async /api/analyze
background-thread path, so the test doesn't need to poll or sleep.
"""

import io
import time

from backend.services import session_service as sess
from backend.services.analysis_service import run_analysis


def test_end_to_end_classification_flow(app, client, classification_csv_bytes):
    upload_resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(classification_csv_bytes), "churn.csv")},
        content_type="multipart/form-data",
    )
    assert upload_resp.status_code == 201
    session_id = upload_resp.get_json()["session_id"]

    # Run synchronously (same function the async endpoint calls internally)
    run_analysis(session_id, target_column="churn", groq_api_key=None)

    status = sess.read_status(session_id)
    assert status["stage"] == "completed", status

    results_resp = client.get(f"/api/results/{session_id}")
    assert results_resp.status_code == 200
    results = results_resp.get_json()["results"]
    assert results["model_comparison"]["best_model"] is not None

    report_resp = client.get(f"/api/report/{session_id}")
    assert report_resp.status_code == 200
    report = report_resp.get_json()["report"]
    assert report["ai_explanation_source"] in ("ai", "fallback")

    schema_resp = client.get(f"/api/predict-schema/{session_id}")
    assert schema_resp.status_code == 200
    schema = schema_resp.get_json()["schema"]

    # Missing features -> 400
    bad_predict = client.post(f"/api/predict/{session_id}", json={"features": {}})
    assert bad_predict.status_code == 400

    # Valid prediction using first row of the original data as input
    import pandas as pd

    df = pd.read_csv(io.BytesIO(classification_csv_bytes))
    first_row = {
        col: (df[col].iloc[0].item() if hasattr(df[col].iloc[0], "item") else df[col].iloc[0])
        for col in schema["feature_columns"]
    }
    predict_resp = client.post(f"/api/predict/{session_id}", json={"features": first_row})
    assert predict_resp.status_code == 200
    body = predict_resp.get_json()
    assert "prediction" in body


def test_analyze_rejects_missing_target(client, classification_csv_bytes):
    upload_resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(classification_csv_bytes), "churn.csv")},
        content_type="multipart/form-data",
    )
    session_id = upload_resp.get_json()["session_id"]

    resp = client.post("/api/analyze", json={"session_id": session_id})
    assert resp.status_code == 400


def test_analyze_rejects_unknown_session(client):
    resp = client.post(
        "/api/analyze",
        json={"session_id": "session_99999999_999999_deadbeef", "target_column": "x"},
    )
    assert resp.status_code == 404


def test_predict_before_analysis_completes_returns_409(client, classification_csv_bytes):
    upload_resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(classification_csv_bytes), "churn.csv")},
        content_type="multipart/form-data",
    )
    session_id = upload_resp.get_json()["session_id"]

    resp = client.post(f"/api/predict/{session_id}", json={"features": {}})
    assert resp.status_code == 409
