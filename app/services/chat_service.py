"""Business logic for chat: querying the RAG pipeline and persisting conversation history."""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session

from app.config import get_settings
from app.config.logging import logger
from app.database.models import ChatMessage
from app.rag.query_engine import RagAnswer, query


def get_or_create_session_id(session_id: str | None) -> str:
    return session_id or str(uuid.uuid4())


def ask_question(db: Session, session_id: str, question: str) -> tuple[ChatMessage, RagAnswer]:
    """Run a RAG query and persist the question together with its answer.

    Nothing is saved when the query fails: an unanswered question in the history would
    be fed back to the next follow-up rewrite as if it had been answered.
    """
    turns = get_settings().history_turns
    previous = get_history(db, session_id)[-2 * turns :]
    history = [(m.role, m.content) for m in previous]

    asked_at = datetime.now(UTC)  # before the query, so the question sorts first
    start = time.perf_counter()
    rag_answer = query(question, history=history)
    latency_ms = int((time.perf_counter() - start) * 1000)

    sources_payload = [
        {
            "document_name": s.document_name,
            "page_number": s.page_number,
            "text_snippet": s.text_snippet,
            "score": s.score,
        }
        for s in rag_answer.sources
    ]

    user_message = ChatMessage(
        session_id=session_id, role="user", content=question, created_at=asked_at
    )
    assistant_message = ChatMessage(
        session_id=session_id,
        role="assistant",
        content=rag_answer.answer,
        sources_json=json.dumps(sources_payload),
        latency_ms=latency_ms,
        created_at=max(datetime.now(UTC), asked_at + timedelta(microseconds=1)),
    )
    db.add_all([user_message, assistant_message])
    db.commit()
    db.refresh(assistant_message)

    logger.info("Answered question in session {} in {}ms", session_id, latency_ms)
    return assistant_message, rag_answer


def get_history(db: Session, session_id: str) -> list[ChatMessage]:
    """Return the full ordered chat history for a session."""
    return (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )
