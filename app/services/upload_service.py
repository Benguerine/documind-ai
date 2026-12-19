"""Business logic for document upload and ingestion."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from threading import Lock

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.config import get_settings
from app.config.logging import logger
from app.database.models import DocumentRecord
from app.rag.ingestion import ingest_file, validate_extension

TEMP_PREFIX = ".upload-"

_name_locks: dict[str, Lock] = {}
_name_locks_guard = Lock()


class UploadError(Exception):
    """Raised when an uploaded file fails validation or ingestion."""


def _lock_for(filename: str) -> Lock:
    """One lock per file name (case-insensitive, like Windows file names): two uploads
    of the same file are ingested one after the other, never interleaved."""
    with _name_locks_guard:
        return _name_locks.setdefault(filename.lower(), Lock())


def sanitize_filename(raw: str) -> str:
    """Keep only the base name ("..\\..\\x.pdf" -> "x.pdf") and check the extension."""
    name = Path(raw.replace("\\", "/")).name.strip()
    if not name or name in {".", ".."} or name.startswith(TEMP_PREFIX):
        raise UploadError("Missing or invalid filename")
    try:
        validate_extension(name)
    except ValueError as exc:
        raise UploadError(str(exc)) from exc
    return name


def save_upload(file: UploadFile) -> tuple[Path, str]:
    """Copy an upload to a unique temporary file in the upload folder, enforcing the
    size limit. Returns (temporary path, sanitized file name). Blocking: call it from
    a threadpool (FastAPI does so for plain `def` routes)."""
    settings = get_settings()
    filename = sanitize_filename(file.filename or "")
    temp_path = settings.upload_path / f"{TEMP_PREFIX}{uuid.uuid4().hex}{Path(filename).suffix}"
    max_bytes = settings.max_upload_size_mb * 1024 * 1024

    size = 0
    try:
        with temp_path.open("wb") as buffer:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise UploadError(
                        f"File exceeds maximum upload size of {settings.max_upload_size_mb}MB"
                    )
                buffer.write(chunk)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return temp_path, filename


def _other_records(db: Session, filename: str, keep_id: str):
    return db.query(DocumentRecord).filter(
        DocumentRecord.filename == filename, DocumentRecord.id != keep_id
    )


def process_upload(db: Session, temp_path: Path, filename: str | None = None) -> DocumentRecord:
    """Ingest a saved file, move it into place and keep exactly one record per file name.

    On failure the previous indexed version (index and record) is left untouched and the
    failed record is dropped; if there was no previous version, a "failed" record remains.
    """
    settings = get_settings()
    filename = filename or temp_path.name
    with _lock_for(filename):
        record = DocumentRecord(
            filename=filename,
            file_type=Path(filename).suffix.lower(),
            size_bytes=temp_path.stat().st_size,
            status="processing",
        )
        db.add(record)
        db.commit()
        db.refresh(record)

        try:
            result = ingest_file(temp_path, file_name=filename)
        except Exception as exc:
            logger.exception("Ingestion failed for {}", filename)
            temp_path.unlink(missing_ok=True)
            others = _other_records(db, filename, record.id)
            if others.filter(DocumentRecord.status == "indexed").count():
                db.delete(record)  # the previous version is still indexed and listed
            else:
                record.status = "failed"
                others.delete(synchronize_session=False)
            db.commit()
            raise UploadError(f"Failed to ingest {filename}: {exc}") from exc

        try:
            os.replace(temp_path, settings.upload_path / filename)
        except OSError as exc:  # e.g. the old copy is open in a PDF viewer on Windows
            logger.warning("Indexed {}, but could not store the file: {}", filename, exc)
            temp_path.unlink(missing_ok=True)

        record.num_chunks = result.num_chunks
        record.status = result.status
        _other_records(db, filename, record.id).delete(synchronize_session=False)
        db.commit()
        db.refresh(record)
        return record


def mark_interrupted_uploads(db: Session) -> int:
    """At startup: uploads still "processing" were interrupted by a restart."""
    count = (
        db.query(DocumentRecord)
        .filter(DocumentRecord.status == "processing")
        .update({DocumentRecord.status: "failed"}, synchronize_session=False)
    )
    db.commit()
    for leftover in get_settings().upload_path.glob(f"{TEMP_PREFIX}*"):
        leftover.unlink(missing_ok=True)
    return count


def list_documents(db: Session) -> list[DocumentRecord]:
    """Return all uploaded document records, most recent first."""
    return db.query(DocumentRecord).order_by(DocumentRecord.uploaded_at.desc()).all()

