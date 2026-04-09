"""
Tests for the FastAPI endpoints.
"""

import os
import sys
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PRESENT = os.path.exists(os.path.join(MODELS_DIR, "model.pkl"))

SAMPLE_RESUME = """
Experienced Software Engineer with 5 years of experience in Python development.
Strong background in machine learning, data analysis with pandas and numpy.
Built REST APIs using FastAPI and Flask. Deployed on AWS using Docker.
Proficient in SQL, NoSQL databases and cloud infrastructure management.
"""


@pytest.fixture(scope="module")
def client():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))
    from main import app
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_status(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert data["status"] in ("healthy", "degraded")

    def test_health_has_version(self, client):
        data = client.get("/health").json()
        assert "version" in data

    def test_health_has_timestamp(self, client):
        data = client.get("/health").json()
        assert "timestamp" in data


class TestRootEndpoint:
    def test_root_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")

    def test_api_info_has_name(self, client):
        data = client.get("/api/info").json()
        assert "name" in data


@pytest.mark.skipif(not MODEL_PRESENT, reason="Model artifacts not available yet")
class TestPredictEndpoint:
    def test_predict_returns_200(self, client):
        response = client.post("/predict", json={"resume_text": SAMPLE_RESUME})
        assert response.status_code == 200

    def test_predict_has_required_fields(self, client):
        data = client.post("/predict", json={"resume_text": SAMPLE_RESUME}).json()
        assert "predicted_role" in data
        assert "confidence" in data
        assert "top_3_roles" in data
        assert "extracted_skills" in data
        assert "processing_time_ms" in data

    def test_predict_confidence_in_range(self, client):
        data = client.post("/predict", json={"resume_text": SAMPLE_RESUME}).json()
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_empty_text_422(self, client):
        response = client.post("/predict", json={"resume_text": ""})
        assert response.status_code == 422

    def test_predict_short_text_422(self, client):
        # Less than 50 chars
        response = client.post("/predict", json={"resume_text": "Short text."})
        assert response.status_code == 422

    def test_batch_predict_returns_200(self, client):
        response = client.post(
            "/predict/batch",
            json={"resumes": [SAMPLE_RESUME, SAMPLE_RESUME]}
        )
        assert response.status_code == 200

    def test_batch_predict_count(self, client):
        data = client.post(
            "/predict/batch",
            json={"resumes": [SAMPLE_RESUME, SAMPLE_RESUME]}
        ).json()
        assert data["count"] == 2
        assert len(data["results"]) == 2
