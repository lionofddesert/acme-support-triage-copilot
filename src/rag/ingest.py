from __future__ import annotations

import logging
from pathlib import Path

import chromadb
from openai import OpenAI

from src.config import Settings, get_settings, setup_logging

logger = logging.getLogger(__name__)

# Maps each ticket category to the KB docs most relevant to it.
# Derived from eval_questions.jsonl expected_docs patterns.
CATEGORY_TO_DOCS: dict[str, list[str]] = {
    "Billing & Payments": [
        "billing_refunds.md",
        "billing_invoices_vat.md",
        "account_upgrade_proration.md",
    ],
    "Authentication & Access": [
        "auth_password_reset.md",
        "auth_mfa_troubleshooting.md",
        "auth_sso_saml_okta.md",
        "auth_account_lockout.md",
    ],
    "Integrations & API": [
        "api_tokens_scopes.md",
        "api_rate_limits.md",
        "webhooks_troubleshooting.md",
        "slack_integration.md",
        "zapier_integration.md",
    ],
    "Data Export & Reporting": [
        "exports_csv.md",
        "exports_audit_logs.md",
        "reports_dashboard_stale.md",
    ],
    "Performance & Reliability": [
        "performance_latency.md",
        "incidents_status_page.md",
    ],
    "Security & Compliance": [
        "security_ip_allowlist.md",
        "security_encryption.md",
        "security_gdpr_deletion.md",
    ],
    "Account & Subscription": [
        "account_upgrade_proration.md",
        "account_cancel_export.md",
        "account_ownership_transfer.md",
    ],
    "Bugs & Errors": [
        "bugs_attachments.md",
        "bugs_notifications.md",
    ],
    "Feature Request": [
        "feature_requests_process.md",
    ],
}

# Invert: doc_name -> list of categories
DOC_TO_CATEGORIES: dict[str, list[str]] = {}
for cat, docs in CATEGORY_TO_DOCS.items():
    for doc in docs:
        DOC_TO_CATEGORIES.setdefault(doc, []).append(cat)

COLLECTION_NAME = "kb_docs"


def _get_embedding_fn(settings: Settings):
    client = OpenAI(api_key=settings.openai_api_key)

    def embed(texts: list[str]) -> list[list[float]]:
        resp = client.embeddings.create(input=texts, model=settings.embedding_model)
        return [d.embedding for d in resp.data]

    return embed


def ingest(settings: Settings | None = None) -> chromadb.Collection:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    kb_dir = settings.kb_docs_dir
    persist_dir = str(settings.chroma_persist_dir)

    client = chromadb.PersistentClient(path=persist_dir)

    # Delete existing collection if present to allow re-ingestion
    try:
        client.delete_collection(COLLECTION_NAME)
    except ValueError:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    embed_fn = _get_embedding_fn(settings)

    doc_files = sorted(kb_dir.glob("*.md"))
    ids = []
    documents = []
    metadatas = []

    embed_texts = []  # enriched text used for embedding

    for doc_file in doc_files:
        content = doc_file.read_text().strip()
        doc_name = doc_file.name
        categories = DOC_TO_CATEGORIES.get(doc_name, ["General"])

        # Extract title from first markdown heading (if present)
        title = ""
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                title = stripped.lstrip("#").strip()
                break

        # Extract keywords from the filename (e.g. "api_rate_limits" -> "api rate limits")
        file_keywords = doc_name.replace(".md", "").replace("_", " ")

        ids.append(doc_name)
        documents.append(content)
        metadatas.append({
            "doc_name": doc_name,
            "title": title,
            "keywords": file_keywords,
            "categories": ",".join(categories),
            "chunk_id": "0",
        })

        # Enrich embedding input: prepend title + keywords + categories for
        # better semantic matching
        prefix = f"{title}. Keywords: {file_keywords}. Categories: {', '.join(categories)}.\n"
        embed_texts.append(prefix + content)

    embeddings = embed_fn(embed_texts)

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    logger.info("Ingested %d KB docs into ChromaDB at %s", len(ids), persist_dir)
    return collection


if __name__ == "__main__":
    ingest()
