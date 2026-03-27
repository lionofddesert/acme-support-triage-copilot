from __future__ import annotations

from pydantic import BaseModel, Field


class TicketInput(BaseModel):
    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)


class AnswerInput(BaseModel):
    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    user_question: str | None = None


class ConfidenceScore(BaseModel):
    category: float
    priority: float


class TriageResponse(BaseModel):
    category: str
    priority: str
    confidence: ConfidenceScore


class Citation(BaseModel):
    doc: str
    chunk_id: str
    snippet: str


class AnswerResponse(BaseModel):
    triage: TriageResponse
    draft_reply: str
    internal_next_steps: list[str]
    citations: list[Citation]


class HealthResponse(BaseModel):
    status: str
    ml_model_loaded: bool
    kb_indexed: bool
