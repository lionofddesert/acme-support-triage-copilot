from unittest.mock import MagicMock, patch

import pytest

from src.ml.model import TriageResult
from src.pipeline import Pipeline


class TestPipelineIntegration:
    def test_needs_human_review_low_category_confidence(self):
        pipeline = Pipeline.__new__(Pipeline)
        triage = TriageResult(
            category="Billing & Payments",
            priority="P2",
            category_confidence=0.4,
            priority_confidence=0.9,
        )
        assert pipeline._needs_human_review(triage) is True

    def test_needs_human_review_low_p0_confidence(self):
        pipeline = Pipeline.__new__(Pipeline)
        triage = TriageResult(
            category="Security & Compliance",
            priority="P0",
            category_confidence=0.8,
            priority_confidence=0.3,
        )
        assert pipeline._needs_human_review(triage) is True

    def test_no_human_review_for_confident_prediction(self):
        pipeline = Pipeline.__new__(Pipeline)
        triage = TriageResult(
            category="Billing & Payments",
            priority="P2",
            category_confidence=0.9,
            priority_confidence=0.85,
        )
        assert pipeline._needs_human_review(triage) is False

    def test_enrich_next_steps_p0(self):
        pipeline = Pipeline.__new__(Pipeline)
        triage = TriageResult(
            category="Security & Compliance",
            priority="P0",
            category_confidence=0.9,
            priority_confidence=0.9,
        )
        enriched = pipeline._enrich_next_steps(
            ["Investigate the issue"], triage, needs_human_review=False
        )
        assert any("escalat" in s.lower() for s in enriched)
        assert any("status page" in s.lower() for s in enriched)

    def test_enrich_next_steps_p1(self):
        pipeline = Pipeline.__new__(Pipeline)
        triage = TriageResult(
            category="Billing & Payments",
            priority="P1",
            category_confidence=0.9,
            priority_confidence=0.85,
        )
        enriched = pipeline._enrich_next_steps(
            ["Process refund"], triage, needs_human_review=False
        )
        assert any("follow up" in s.lower() for s in enriched)

    def test_enrich_next_steps_human_review(self):
        pipeline = Pipeline.__new__(Pipeline)
        triage = TriageResult(
            category="Bugs & Errors",
            priority="P2",
            category_confidence=0.4,
            priority_confidence=0.9,
        )
        enriched = pipeline._enrich_next_steps(
            ["Debug the issue"], triage, needs_human_review=True
        )
        assert any("human review" in s.lower() for s in enriched)
