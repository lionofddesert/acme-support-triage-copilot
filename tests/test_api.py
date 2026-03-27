from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.api.routes import set_pipeline
from src.ml.model import TriageResult
from src.pipeline import PipelineResult


@pytest.fixture
def mock_pipeline():
    pipeline = MagicMock()
    pipeline.triage_only.return_value = TriageResult(
        category="Billing & Payments",
        priority="P1",
        category_confidence=0.92,
        priority_confidence=0.85,
    )
    pipeline.run.return_value = PipelineResult(
        triage={
            "category": "Billing & Payments",
            "priority": "P1",
            "confidence": {"category": 0.92, "priority": 0.85},
        },
        draft_reply="We apologize for the billing issue. Here's how to resolve it...",
        internal_next_steps=["Follow up within 4 hours"],
        citations=[
            {"doc": "billing_refunds.md", "chunk_id": "0", "snippet": "Refund policy..."}
        ],
    )
    return pipeline


@pytest.fixture
def client(mock_pipeline):
    set_pipeline(mock_pipeline)
    return TestClient(app, raise_server_exceptions=False)


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["ml_model_loaded"] is True


class TestTriageEndpoint:
    def test_triage_returns_prediction(self, client):
        resp = client.post(
            "/triage",
            json={"subject": "Billing issue", "body": "Double charged"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["category"] == "Billing & Payments"
        assert data["priority"] == "P1"
        assert 0 <= data["confidence"]["category"] <= 1

    def test_triage_invalid_input(self, client):
        resp = client.post("/triage", json={"subject": "", "body": "test"})
        assert resp.status_code == 422


class TestAnswerEndpoint:
    def test_answer_returns_full_response(self, client):
        resp = client.post(
            "/answer",
            json={
                "subject": "Billing issue",
                "body": "I was charged twice",
                "user_question": "Can I get a refund?",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "triage" in data
        assert "draft_reply" in data
        assert isinstance(data["internal_next_steps"], list)
        assert isinstance(data["citations"], list)

    def test_answer_without_user_question(self, client):
        resp = client.post(
            "/answer",
            json={"subject": "Billing issue", "body": "I was charged twice"},
        )
        assert resp.status_code == 200
