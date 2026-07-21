from app.database.models import Base, ChatMessage, DocumentRecord, Feedback, FeedbackValue
from app.database.session import SessionLocal, engine, get_db


def init_db() -> None:
    """Create all databse tables if they don't aleardy exist."""
    Base.metadata.create_all(bind=engine)


__all__ = [
    "Base",
    "ChatMessage",
    "CocumentRecord",
    "Feedback", 
    "FeedbackValue",
    "SessionLocal", 
    "engine", 
    "get_db",
    "init_db",

]