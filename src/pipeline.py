from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

from src.config import Settings, get_settings
from src.ml.model import TriageModel, TriageResult
from src.rag.generator import GeneratedResponse, Generator
from src.rag.retriever import Retriever

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.6
P0_CONFIDENCE_THRESHOLD = 0.5


@dataclass
class PipelineResult:
    triage: dict
    draft_reply: str
    internal_next_steps: list[str]
    citations: list[dict]


class Pipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.triage_model = TriageModel(self.settings.artifacts_dir)
        self.retriever = Retriever(self.settings)
        self.generator = Generator(self.settings)

    def run(
        self,
        subject: str,
        body: str,
        user_question: str | None = None,
    ) -> PipelineResult:
        # ML triage
        triage = self.triage_model.predict(subject, body)
        logger.info(
            "Triage: category=%s (%.2f), priority=%s (%.2f)",
            triage.category,
            triage.category_confidence,
            triage.priority,
            triage.priority_confidence,
        )

        # Determine routing flags
        needs_human_review = self._needs_human_review(triage)

        # Category-aware retrieval
        query = f"{subject} {body}"
        if user_question:
            query += f" {user_question}"

        retrieved = self.retriever.retrieve(
            query=query,
            category=triage.category,
            category_confidence=triage.category_confidence,
        )
        logger.info("Retrieved %d docs", len(retrieved))

        # Priority-adjusted generation
        response = self.generator.generate(
            subject=subject,
            body=body,
            priority=triage.priority,
            retrieved_docs=retrieved,
            user_question=user_question,
            needs_human_review=needs_human_review,
        )

        # Enrich internal_next_steps based on priority
        next_steps = self._enrich_next_steps(
            response.internal_next_steps, triage, needs_human_review
        )

        return PipelineResult(
            triage={
                "category": triage.category,
                "priority": triage.priority,
                "confidence": {
                    "category": triage.category_confidence,
                    "priority": triage.priority_confidence,
                },
            },
            draft_reply=response.draft_reply,
            internal_next_steps=next_steps,
            citations=response.citations,
        )

    def triage_only(self, subject: str, body: str) -> TriageResult:
        return self.triage_model.predict(subject, body)

    def _needs_human_review(self, triage: TriageResult) -> bool:
        if triage.category_confidence < CONFIDENCE_THRESHOLD:
            return True
        if (
            triage.priority == "P0"
            and triage.priority_confidence < P0_CONFIDENCE_THRESHOLD
        ):
            return True
        return False

    def _enrich_next_steps(
        self,
        steps: list[str],
        triage: TriageResult,
        needs_human_review: bool,
    ) -> list[str]:
        enriched = list(steps)

        if needs_human_review and not any("human review" in s.lower() for s in enriched):
            enriched.insert(0, "FLAG: Needs human review — low triage confidence")

        if triage.priority == "P0":
            escalation_items = [
                "ESCALATE: Page on-call engineering immediately",
                "Update customer-facing status page if widespread",
            ]
            for item in escalation_items:
                if not any(item.lower() in s.lower() for s in enriched):
                    enriched.append(item)
        elif triage.priority == "P1":
            followup = "Follow up within 4 hours; check for related tickets"
            if not any("follow up" in s.lower() for s in enriched):
                enriched.append(followup)

        return enriched
