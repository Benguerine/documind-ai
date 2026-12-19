"""Health check endpoint."""

from __future__ import annotations

import httpx
from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from app import __version__
from app.api.schemas import HealthResponse
from app.config import get_settings
from app.rag.engine import collection_count

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Report application health, including Ollama reachability and vector store size."""
    settings = get_settings()

    ollama_reachable = False
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            ollama_reachable = resp.status_code == 200
    except Exception:
        ollama_reachable = False

    try:
        vector_count = await run_in_threadpool(collection_count)  # Chroma is blocking
    except Exception:
        vector_count = 0

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=__version__,
        ollama_reachable=ollama_reachable,
        vector_count=vector_count,
    )
