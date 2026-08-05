"""Feedback endpoints for rating chat responses."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.schemas import FeedbackRequest, FeedbackResponse
from app.database import get_db
from app.services.feedback_service import FeedbackError, feedback_summary, record_feedback

router = APIRouter(prefix="/feedback", tags=["feedback"])


@router.post("", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    request: FeedbackRequest, db: Session = Depends(get_db)
) -> FeedbackResponse:
    """Submit thumbs up/down feedback for an assistant response."""
    try:
        feedback = record_feedback(
            db, request.message_id, request.question, request.answer, request.feedback
        )
    except FeedbackError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return FeedbackResponse.model_validate(feedback)


@router.get("/summary")
async def get_feedback_summary(db: Session = Depends(get_db)) -> dict[str, int]:
    """Return aggregate counts of helpful vs not-helpful feedback."""
    return feedback_summary(db)
