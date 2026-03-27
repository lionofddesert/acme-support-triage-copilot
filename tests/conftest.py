from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(
        openai_api_key="test-key",
        artifacts_dir=Path(__file__).resolve().parent.parent / "artifacts",
        data_dir=Path(__file__).resolve().parent.parent / "data",
        chroma_persist_dir=tmp_path / "chroma_db",
        log_level="WARNING",
    )


@pytest.fixture
def sample_tickets():
    return [
        {
            "subject": "Payment failed but card was charged",
            "body": "I was charged $99 but my subscription shows as expired.",
        },
        {
            "subject": "Cannot login with SSO",
            "body": "Getting 'Invalid SAML response' when trying to login via Okta.",
        },
        {
            "subject": "API returns 429 errors",
            "body": "We're hitting rate limits after only 10 requests per minute.",
        },
        {
            "subject": "Feature request: bulk tag tickets",
            "body": "Would love a dark mode for agents who work night shifts. Any timeline?",
        },
        {
            "subject": "Need help creating API token",
            "body": "We're getting 429 rate limits after only a few requests/min. Our use case is syncing tickets to our data warehouse.",
        },
    ]
