from app.database.models import Base, ChatMessage, DocumentRecord, Feedback, FeedbackValue
from app.database.session import SessionLocal, engine, get_db


def init_db() -> None:
    """Create all database tables if they don't already exist."""
    Base.metadata.create_all(bind=engine)


__all__ = [
    "Base",
    "ChatMessage",
    "DocumentRecord",
    "Feedback",
    "FeedbackValue",
    "SessionLocal",
    "engine",
    "get_db",
    "init_db",
]
