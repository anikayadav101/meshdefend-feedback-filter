import pytest
from fastapi.testclient import TestClient
from main import app, _jobs

client = TestClient(app)


def test_health_check():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Feedback Filter API is running"}


def test_list_files():
    response = client.get("/api/files")
    assert response.status_code == 200
    assert "files" in response.json()


def test_analyze_returns_202_with_job_id(tmp_path):
    """POST /api/analyze must return 202 immediately with a job_id — no blocking."""
    (tmp_path / "sample_notes.txt").write_text("Need better retry logic.", encoding="utf-8")
    response = client.post("/api/analyze", params={"input_dir": str(tmp_path)})
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert "job_id" in body


def test_analyze_empty_dir_returns_400(tmp_path):
    """POST /api/analyze with an empty directory must return 400, not 500."""
    response = client.post("/api/analyze", params={"input_dir": str(tmp_path)})
    assert response.status_code == 400


def test_job_status_queued(tmp_path):
    """GET /api/jobs/{job_id} returns the job record created by POST /api/analyze."""
    (tmp_path / "acme_notes.txt").write_text("SSO is missing.", encoding="utf-8")
    post = client.post("/api/analyze", params={"input_dir": str(tmp_path)})
    job_id = post.json()["job_id"]

    status = client.get(f"/api/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["job_id"] == job_id
    assert status.json()["status"] in {"queued", "processing", "complete", "failed"}


def test_job_status_not_found():
    """GET /api/jobs/<unknown> must return 404."""
    response = client.get("/api/jobs/does-not-exist")
    assert response.status_code == 404


def test_list_jobs_contains_submitted_job(tmp_path):
    """GET /api/jobs must include jobs created in this session."""
    (tmp_path / "globex_notes.txt").write_text("Retention policy needed.", encoding="utf-8")
    post = client.post("/api/analyze", params={"input_dir": str(tmp_path)})
    job_id = post.json()["job_id"]

    listing = client.get("/api/jobs")
    assert listing.status_code == 200
    ids = [j["job_id"] for j in listing.json()["jobs"]]
    assert job_id in ids
