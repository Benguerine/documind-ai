"""
"""

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy import Enum as SqlEnum
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass

def _uuid() -> str:
    return str(uuid.uuid4())


class DocumentRecord(Base):
    """Metadata for an uploaded document."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    filename: Mapped[str] = mapped_column(String, nullable=False)
    file_type: Mapped[str] = mapped_column(String, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    num_chunks: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String, default="processing")
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


class ChatMessage(Base):
    "A single message within a chat session."

    __tablename__="chat_messages"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(String, index=True, nullable=False)
    role: Mapped[str] = mapped_column(String, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    sources_json : Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms : Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at : Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))

    feedback : Mapped["Feedback | None"] = relationship(
        back_populates="message", uselist=False, cascade="all, delete-orphan"
    )

class FeedbackValue(StrEnum):
    HELPFUL = "helpful"
    NOT_HELPFUL = "not_helpful"


class Feedback(Base):
    """User feedback attached to an assistant chat message."""

    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    message_id: Mapped[str] = mapped_column(ForeignKey("chat_messages.id"), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    feedback: Mapped[FeedbackValue] = mapped_column(SqlEnum(FeedbackValue), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))

    message: Mapped["ChatMessage"] = relationship(back_populates="feedback")