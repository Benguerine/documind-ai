"""FastAPI application factory and entrypoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.routes import chat, feedback, health, upload
from app.config import get_settings
from app.config.logging import configure_logging, logger
from app.database import SessionLocal, init_db
from app.rag.engine import configure_llama_index
from app.services.upload_service import mark_interrupted_uploads


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Application startup and shutdown lifecycle."""
    configure_logging()
    logger.info("Starting DocuMind AI backend...")
    init_db()
    with SessionLocal() as db:
        interrupted = mark_interrupted_uploads(db)
    if interrupted:
        logger.warning("Marked {} interrupted upload(s) as failed", interrupted)
    configure_llama_index()
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down DocuMind AI backend.")


def create_app() -> FastAPI:
    """Application factory to build the configured FastAPI instance."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description="A local RAG application to chat with your own documents.",
        version=__version__,
        lifespan=lifespan,
    )

    # No CORS middleware: the web interface is served by this app (same origin), and
    # allowing any origin would let every website you visit read your local documents.

    app.include_router(health.router)
    app.include_router(upload.router)
    app.include_router(chat.router)
    app.include_router(feedback.router)

    # The web interface (web/index.html, style.css, app.js) is served at "/".
    # Mounted last, so the API routes above take precedence.
    web_dir = Path(__file__).resolve().parents[1] / "web"
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app()
