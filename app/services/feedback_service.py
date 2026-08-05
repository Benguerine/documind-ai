"""Business logic for storing and retrieving user feedback on chat responses."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.database.models import ChatMessage, Feedback, FeedbackValue


class FeedbackError(Exception):
    """Raised when feedback cannot be recorded."""


def record_feedback(
    db: Session, message_id: str, question: str, answer: str, feedback_value: FeedbackValue
) -> Feedback:
    """Persist feedback for a given assistant chat message."""
    message = db.query(ChatMessage).filter(ChatMessage.id == message_id).first()
    if message is None:
        raise FeedbackError(f"Chat message '{message_id}' not found")

    existing = db.query(Feedback).filter(Feedback.message_id == message_id).first()
    if existing is not None:
        existing.feedback = feedback_value
        db.commit()
        db.refresh(existing)
        return existing

    feedback = Feedback(
        message_id=message_id,
        question=question,
        answer=answer,
        feedback=feedback_value,
    )
    db.add(feedback)
    db.commit()
    db.refresh(feedback)
    return feedback


def feedback_summary(db: Session) -> dict[str, int]:
    """Return counts of helpful vs not-helpful feedback for simple analytics."""
    helpful = db.query(Feedback).filter(Feedback.feedback == FeedbackValue.HELPFUL).count()
    not_helpful = db.query(Feedback).filter(Feedback.feedback == FeedbackValue.NOT_HELPFUL).count()
    return {"helpful": helpful, "not_helpful": not_helpful}
