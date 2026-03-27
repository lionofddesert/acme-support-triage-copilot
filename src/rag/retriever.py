from __future__ import annotations

import logging
from dataclasses import dataclass

import chromadb
from openai import OpenAI

from src.config import Settings, get_settings
from src.rag.ingest import CATEGORY_TO_DOCS, COLLECTION_NAME

logger = logging.getLogger(__name__)


@dataclass
class RetrievedDoc:
    doc_name: str
    chunk_id: str
    snippet: str
    relevance_score: float


class Retriever:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        client = chromadb.PersistentClient(
            path=str(self.settings.chroma_persist_dir)
        )
        self.collection = client.get_collection(COLLECTION_NAME)
        self._openai = OpenAI(api_key=self.settings.openai_api_key)

    def _embed(self, text: str) -> list[float]:
        resp = self._openai.embeddings.create(
            input=[text], model=self.settings.embedding_model
        )
        return resp.data[0].embedding

    def retrieve(
        self,
        query: str,
        category: str | None = None,
        category_confidence: float = 1.0,
        top_k: int = 5,
    ) -> list[RetrievedDoc]:
        embedding = self._embed(query)

        # Stage 1: category-filtered retrieval if confidence is high
        if category and category_confidence >= 0.6:
            category_docs = CATEGORY_TO_DOCS.get(category, [])
            if category_docs:
                results = self.collection.query(
                    query_embeddings=[embedding],
                    n_results=min(top_k, len(category_docs)),
                    where={"doc_name": {"$in": category_docs}},
                    include=["documents", "metadatas", "distances"],
                )
                filtered = self._parse_results(results)
                if filtered:
                    # Also add some unfiltered results for breadth
                    unfiltered = self._query_unfiltered(embedding, top_k=3)
                    seen = {d.doc_name for d in filtered}
                    for doc in unfiltered:
                        if doc.doc_name not in seen:
                            filtered.append(doc)
                    return filtered[:top_k]

        # Stage 2: unfiltered fallback
        return self._query_unfiltered(embedding, top_k=top_k)

    def _query_unfiltered(
        self, embedding: list[float], top_k: int
    ) -> list[RetrievedDoc]:
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return self._parse_results(results)

    def _parse_results(self, results: dict) -> list[RetrievedDoc]:
        docs = []
        if not results["documents"] or not results["documents"][0]:
            return docs
        for doc_text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB returns cosine distance; convert to similarity
            score = 1.0 - dist
            docs.append(
                RetrievedDoc(
                    doc_name=meta["doc_name"],
                    chunk_id=meta.get("chunk_id", "0"),
                    snippet=doc_text,
                    relevance_score=round(score, 4),
                )
            )
        return docs
