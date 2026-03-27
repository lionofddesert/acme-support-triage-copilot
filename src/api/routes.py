from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    AnswerInput,
    AnswerResponse,
    Citation,
    ConfidenceScore,
    HealthResponse,
    TicketInput,
    TriageResponse,
)
from src.pipeline import Pipeline

logger = logging.getLogger(__name__)

router = APIRouter()

_pipeline: Pipeline | None = None


def set_pipeline(pipeline: Pipeline) -> None:
    global _pipeline
    _pipeline = pipeline


def get_pipeline() -> Pipeline:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return _pipeline


@router.get("/health", response_model=HealthResponse)
async def health():
    loaded = _pipeline is not None
    return HealthResponse(
        status="healthy" if loaded else "starting",
        ml_model_loaded=loaded,
        kb_indexed=loaded,
    )


@router.post("/triage", response_model=TriageResponse)
async def triage(ticket: TicketInput):
    pipeline = get_pipeline()
    result = pipeline.triage_only(ticket.subject, ticket.body)
    return TriageResponse(
        category=result.category,
        priority=result.priority,
        confidence=ConfidenceScore(
            category=result.category_confidence,
            priority=result.priority_confidence,
        ),
    )


@router.post("/answer", response_model=AnswerResponse)
async def answer(input_data: AnswerInput):
    pipeline = get_pipeline()
    result = pipeline.run(
        subject=input_data.subject,
        body=input_data.body,
        user_question=input_data.user_question,
    )
    return AnswerResponse(
        triage=TriageResponse(
            category=result.triage["category"],
            priority=result.triage["priority"],
            confidence=ConfidenceScore(**result.triage["confidence"]),
        ),
        draft_reply=result.draft_reply,
        internal_next_steps=result.internal_next_steps,
        citations=[
            Citation(
                doc=c.get("doc", ""),
                chunk_id=c.get("chunk_id", "0"),
                snippet=c.get("snippet", ""),
            )
            for c in result.citations
        ],
    )
