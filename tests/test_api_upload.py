import io


def test_upload_rejects_non_csv(client):
    resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b"not a csv"), "data.txt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert resp.get_json()["success"] is False


def test_upload_rejects_empty_file(client):
    resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b""), "empty.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_upload_rejects_no_file_part(client):
    resp = client.post("/api/upload", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_upload_accepts_valid_csv_and_returns_columns(client, classification_csv_bytes):
    resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(classification_csv_bytes), "churn.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["success"] is True
    assert "session_id" in data
    assert "churn" in data["columns"]


def test_upload_rejects_single_column_csv(client):
    resp = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b"onlycol\n1\n2\n3\n"), "single.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400


def test_status_for_unknown_session_returns_404(client):
    resp = client.get("/api/status/session_99999999_999999_deadbeef")
    assert resp.status_code == 404
