import pytest

from src.ml.model import TriageModel

VALID_CATEGORIES = [
    "Account & Subscription",
    "Authentication & Access",
    "Billing & Payments",
    "Bugs & Errors",
    "Data Export & Reporting",
    "Feature Request",
    "Integrations & API",
    "Performance & Reliability",
    "Security & Compliance",
]
VALID_PRIORITIES = ["P0", "P1", "P2"]


@pytest.fixture
def model(settings):
    return TriageModel(settings.artifacts_dir)


class TestTriageModel:
    def test_predict_returns_valid_category(self, model):
        result = model.predict("Payment issue", "Card was charged twice")
        assert result.category in VALID_CATEGORIES

    def test_predict_returns_valid_priority(self, model):
        result = model.predict("Payment issue", "Card was charged twice")
        assert result.priority in VALID_PRIORITIES

    def test_confidence_in_range(self, model):
        result = model.predict("Test subject", "Test body")
        assert 0.0 <= result.category_confidence <= 1.0
        assert 0.0 <= result.priority_confidence <= 1.0

    def test_billing_ticket_classified_correctly(self, model):
        result = model.predict(
            "Refund request",
            "I was double charged on my last invoice. Please refund.",
        )
        assert result.category == "Billing & Payments"

    def test_auth_ticket_classified_correctly(self, model):
        result = model.predict(
            "SSO login broken",
            "SAML assertion error when logging in via Okta SSO.",
        )
        assert result.category == "Authentication & Access"

    def test_critical_outage_gets_high_priority(self, model):
        result = model.predict(
            "Complete system outage",
            "All users across the organization cannot access the platform. "
            "500 errors on every endpoint. This is a critical production outage.",
        )
        assert result.priority in ["P0", "P1"]

    def test_empty_body(self, model):
        result = model.predict("Help needed", "")
        assert result.category in VALID_CATEGORIES
        assert result.priority in VALID_PRIORITIES

    def test_batch_predictions(self, model, sample_tickets):
        for ticket in sample_tickets:
            result = model.predict(ticket["subject"], ticket["body"])
            assert result.category in VALID_CATEGORIES
            assert result.priority in VALID_PRIORITIES
