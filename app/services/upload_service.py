"""Business logic for document upload and ingestion."""

from __future__ import annotations

from pathlib import Path

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.config import get_settings
from app.config.logging import logger
from app.database.models import DocumentRecord
from app.rag.ingestion import ingest_file, validate_extension


class UploadError(Exception):
    """Raised when an uploaded file fails validation or ingestion."""


async def save_upload(file: UploadFile) -> Path:
    """Persist an uploaded file to disk, enforcing size and extension limits."""
    settings = get_settings()
    validate_extension(file.filename or "")

    destination = settings.upload_path / file.filename  # type: ignore[operator]
    max_bytes = settings.max_upload_size_mb * 1024 * 1024

    size = 0
    with destination.open("wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                buffer.close()
                destination.unlink(missing_ok=True)
                raise UploadError(
                    f"File exceeds maximum upload size of {settings.max_upload_size_mb}MB"
                )
            buffer.write(chunk)

    return destination


def process_upload(db: Session, file_path: Path) -> DocumentRecord:
    """Ingest a saved file into the vector index and persist its metadata."""
    record = DocumentRecord(
        filename=file_path.name,
        file_type=file_path.suffix.lower(),
        size_bytes=file_path.stat().st_size,
        status="processing",
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    try:
        result = ingest_file(file_path)
        record.num_chunks = result.num_chunks
        record.status = result.status
    except Exception as exc:
        logger.exception("Ingestion failed for {}", file_path.name)
        record.status = "failed"
        raise UploadError(f"Failed to ingest {file_path.name}: {exc}") from exc
    finally:
        db.commit()
        db.refresh(record)

    return record


def list_documents(db: Session) -> list[DocumentRecord]:
    """Return all uploaded document records, most recent first."""
    return db.query(DocumentRecord).order_by(DocumentRecord.uploaded_at.desc()).all()
