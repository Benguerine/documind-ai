"""FastAPI application factory and entrypoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, feedback, health, upload
from app.config import get_settings
from app.config.logging import configure_logging, logger
from app.database import init_db
from app.rag.engine import configure_llama_index


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Application startup and shutdown lifecycle."""
    configure_logging()
    logger.info("Starting DocuMind AI backend...")
    init_db()
    configure_llama_index()
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down DocuMind AI backend.")


def create_app() -> FastAPI:
    """Application factory to build the configured FastAPI instance."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description="A production-ready RAG application to chat with your own documents.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(upload.router)
    app.include_router(chat.router)
    app.include_router(feedback.router)

    return app


app = create_app()