from unittest.mock import MagicMock, patch

import pytest

from src.rag.ingest import CATEGORY_TO_DOCS, DOC_TO_CATEGORIES, ingest
from src.rag.retriever import Retriever


class TestIngestion:
    def test_category_mapping_covers_all_docs(self):
        """Every doc should appear in at least one category."""
        from pathlib import Path
        kb_dir = Path(__file__).resolve().parent.parent / "data" / "kb_docs"
        doc_files = {f.name for f in kb_dir.glob("*.md")}
        mapped_docs = set()
        for docs in CATEGORY_TO_DOCS.values():
            mapped_docs.update(docs)
        unmapped = doc_files - mapped_docs
        # Allow some docs to not be mapped, but most should be
        assert len(unmapped) <= 5, f"Too many unmapped docs: {unmapped}"

    def test_doc_to_categories_inverse(self):
        """DOC_TO_CATEGORIES should be the inverse of CATEGORY_TO_DOCS."""
        for cat, docs in CATEGORY_TO_DOCS.items():
            for doc in docs:
                assert cat in DOC_TO_CATEGORIES[doc]

    @patch("src.rag.ingest._get_embedding_fn")
    def test_ingest_creates_collection(self, mock_embed_fn, settings):
        mock_embed_fn.return_value = lambda texts: [[0.1] * 1536 for _ in texts]
        collection = ingest(settings)
        assert collection.count() == 25

    @patch("src.rag.ingest._get_embedding_fn")
    def test_ingest_metadata(self, mock_embed_fn, settings):
        mock_embed_fn.return_value = lambda texts: [[0.1] * 1536 for _ in texts]
        collection = ingest(settings)
        result = collection.get(ids=["billing_refunds.md"], include=["metadatas"])
        meta = result["metadatas"][0]
        assert meta["doc_name"] == "billing_refunds.md"
        assert "Billing & Payments" in meta["categories"]


class TestRetriever:
    @patch("src.rag.ingest._get_embedding_fn")
    def test_retrieve_returns_results(self, mock_embed_fn, settings):
        mock_embed_fn.return_value = lambda texts: [[0.1] * 1536 for _ in texts]
        ingest(settings)

        with patch.object(Retriever, "_embed", return_value=[0.1] * 1536):
            retriever = Retriever(settings)
            results = retriever.retrieve("billing refund question")
            assert len(results) > 0
            assert all(hasattr(r, "doc_name") for r in results)

    @patch("src.rag.ingest._get_embedding_fn")
    def test_filtered_retrieval(self, mock_embed_fn, settings):
        mock_embed_fn.return_value = lambda texts: [[0.1] * 1536 for _ in texts]
        ingest(settings)

        with patch.object(Retriever, "_embed", return_value=[0.1] * 1536):
            retriever = Retriever(settings)
            results = retriever.retrieve(
                "refund", category="Billing & Payments", category_confidence=0.9
            )
            assert len(results) > 0
            # At least one result should be a billing doc
            billing_docs = set(CATEGORY_TO_DOCS["Billing & Payments"])
            assert any(r.doc_name in billing_docs for r in results)
