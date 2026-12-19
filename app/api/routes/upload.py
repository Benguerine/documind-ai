"""Document upload endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.api.schemas import DocumentSchema, UploadResponse
from app.database import get_db
from app.services.upload_service import UploadError, list_documents, process_upload, save_upload

router = APIRouter(prefix="/upload", tags=["upload"])


# Plain `def` routes: FastAPI runs them in its threadpool, so copying, embedding and
# database work never block the event loop (questions keep being answered).


@router.post("", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)) -> UploadResponse:
    """Upload a document (PDF, DOCX, TXT, MD); it is immediately chunked, embedded, and indexed."""
    try:
        temp_path, filename = save_upload(file)
        record = process_upload(db, temp_path, filename)
    except UploadError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return UploadResponse(
        document_id=record.id,
        filename=record.filename,
        status=record.status,
        num_chunks=record.num_chunks,
    )


@router.get("", response_model=list[DocumentSchema])
def get_documents(db: Session = Depends(get_db)) -> list[DocumentSchema]:
    """List all uploaded documents and their indexing status."""
    return [DocumentSchema.model_validate(doc) for doc in list_documents(db)]
