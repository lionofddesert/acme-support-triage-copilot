from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes import router, set_pipeline
from src.config import get_settings, setup_logging
from src.pipeline import Pipeline

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    settings = get_settings()
    logger.info("Starting AcmeDesk Copilot API...")

    pipeline = Pipeline(settings)
    set_pipeline(pipeline)
    logger.info("Pipeline initialized — ready to serve requests")

    yield

    logger.info("Shutting down AcmeDesk Copilot API")


app = FastAPI(
    title="AcmeDesk Support Copilot",
    description="Support Triage + Resolution Copilot API",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)
