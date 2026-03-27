from __future__ import annotations

import logging
from pathlib import Path

from pydantic_settings import BaseSettings

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str = ""
    llm_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"

    # Paths
    artifacts_dir: Path = _PROJECT_ROOT / "artifacts"
    data_dir: Path = _PROJECT_ROOT / "data"
    chroma_persist_dir: Path = _PROJECT_ROOT / "artifacts" / "chroma_db"

    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def kb_docs_dir(self) -> Path:
        return self.data_dir / "kb_docs"

    @property
    def train_csv(self) -> Path:
        return self.data_dir / "tickets_train.csv"

    @property
    def test_csv(self) -> Path:
        return self.data_dir / "tickets_test.csv"

    @property
    def eval_questions(self) -> Path:
        return self.data_dir / "eval_questions.jsonl"

    @property
    def reports_dir(self) -> Path:
        return _PROJECT_ROOT / "reports"


def get_settings() -> Settings:
    return Settings()


def setup_logging(level: str | None = None) -> None:
    lvl = level or get_settings().log_level
    logging.basicConfig(
        level=getattr(logging, lvl.upper(), logging.INFO),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
