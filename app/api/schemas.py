"""Pydantic schemas for API request/response validation."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.database.models import FeedbackValue


class SourceChunkSchema(BaseModel):
    document_name: str
    page_number: int | str | None = None
    text_snippet: str
    score: float | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    message_id: str
    session_id: str
    answer: str
    sources: list[SourceChunkSchema]
    latency_ms: int


class ChatHistoryMessage(BaseModel):
    id: str
    role: str
    content: str
    sources: list[SourceChunkSchema] = Field(default_factory=list)
    created_at: datetime

    model_config = {"from_attributes": True}


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    num_chunks: int


class DocumentSchema(BaseModel):
    id: str
    filename: str
    file_type: str
    size_bytes: int
    num_chunks: int
    status: str
    uploaded_at: datetime

    model_config = {"from_attributes": True}


class FeedbackRequest(BaseModel):
    message_id: str
    question: str
    answer: str
    feedback: FeedbackValue


class FeedbackResponse(BaseModel):
    id: str
    message_id: str
    feedback: FeedbackValue
    timestamp: datetime

    model_config = {"from_attributes": True}


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    ollama_reachable: bool
    vector_count: int