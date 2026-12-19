"""Chat endpoints: ask questions and retrieve conversation history."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.schemas import ChatHistoryMessage, ChatRequest, ChatResponse, SourceChunkSchema
from app.database import get_db
from app.services.chat_service import ask_question, get_history, get_or_create_session_id

router = APIRouter(tags=["chat"])

# Plain `def` routes: retrieval, the LLM call and SQLite are blocking, so FastAPI runs
# them in its threadpool instead of on the event loop.


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    """Ask a question about the uploaded documents and receive an answer with sources."""
    session_id = get_or_create_session_id(request.session_id)

    try:
        assistant_message, rag_answer = ask_question(db, session_id, request.question)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate answer: {exc}",
        ) from exc

    return ChatResponse(
        message_id=assistant_message.id,
        session_id=session_id,
        answer=rag_answer.answer,
        sources=[
            SourceChunkSchema(
                document_name=s.document_name,
                page_number=s.page_number,
                text_snippet=s.text_snippet,
                score=s.score,
            )
            for s in rag_answer.sources
        ],
        latency_ms=assistant_message.latency_ms or 0,
    )


@router.get("/chat/history/{session_id}", response_model=list[ChatHistoryMessage])
def chat_history(session_id: str, db: Session = Depends(get_db)) -> list[ChatHistoryMessage]:
    """Retrieve the full chat history for a given session."""
    messages = get_history(db, session_id)
    result = []
    for message in messages:
        sources = json.loads(message.sources_json) if message.sources_json else []
        result.append(
            ChatHistoryMessage(
                id=message.id,
                role=message.role,
                content=message.content,
                sources=[SourceChunkSchema(**s) for s in sources],
                created_at=message.created_at,
            )
        )
    return result
