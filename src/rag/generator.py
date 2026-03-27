from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from openai import OpenAI

from src.config import Settings, get_settings
from src.rag.prompts import SYSTEM_PROMPT, build_user_prompt
from src.rag.retriever import RetrievedDoc

logger = logging.getLogger(__name__)


@dataclass
class GeneratedResponse:
    draft_reply: str
    internal_next_steps: list[str]
    citations: list[dict]


class Generator:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._client = OpenAI(api_key=self.settings.openai_api_key)

    def generate(
        self,
        subject: str,
        body: str,
        priority: str,
        retrieved_docs: list[RetrievedDoc],
        user_question: str | None = None,
        needs_human_review: bool = False,
    ) -> GeneratedResponse:
        doc_dicts = [
            {"doc_name": d.doc_name, "chunk_id": d.chunk_id, "snippet": d.snippet}
            for d in retrieved_docs
        ]

        user_prompt = build_user_prompt(
            subject=subject,
            body=body,
            priority=priority,
            retrieved_docs=doc_dicts,
            user_question=user_question,
            needs_human_review=needs_human_review,
        )

        response = self._client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )

        raw = response.choices[0].message.content
        parsed = json.loads(raw)

        return GeneratedResponse(
            draft_reply=parsed.get("draft_reply", ""),
            internal_next_steps=parsed.get("internal_next_steps", []),
            citations=parsed.get("citations", []),
        )
