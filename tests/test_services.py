"""Services: one record per file (C1), interrupted uploads (C2), chat history (C3),
concurrent uploads of the same file (C5)."""

from __future__ import annotations

import threading
import time

import pytest

from app.config import get_settings
from app.database.models import ChatMessage, DocumentRecord
from app.rag import engine
from app.rag.query_engine import RagAnswer, SourceChunk
from app.services import chat_service, upload_service
from app.services.upload_service import UploadError, process_upload


def _stage(name: str, text: str):
    """Stage a file the way save_upload does (temporary name in the upload folder)."""
    path = get_settings().upload_path / f"{upload_service.TEMP_PREFIX}{name}"
    path.write_text(text, encoding="utf-8")
    return path


def _records(db, name):
    return db.query(DocumentRecord).filter(DocumentRecord.filename == name).all()


# ---------------------------------------------------------------- C1


def test_reupload_leaves_exactly_one_record(db):
    process_upload(db, _stage("a1.md", "# A\n\nPremière version."), "cours.md")
    second = process_upload(db, _stage("a2.md", "# A\n\nDeuxième version."), "cours.md")
    records = _records(db, "cours.md")
    assert [r.id for r in records] == [second.id]
    assert records[0].status == "indexed"
    stored = get_settings().upload_path / "cours.md"
    assert "Deuxième" in stored.read_text(encoding="utf-8")


def test_failed_reupload_keeps_previous_record_and_drops_the_failed_one(db, monkeypatch):
    first = process_upload(db, _stage("a1.md", "# A\n\nPremière version."), "cours.md")

    def boom(*_a, **_k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(upload_service, "ingest_file", boom)
    staged = _stage("a2.md", "# A\n\nDeuxième version.")
    with pytest.raises(UploadError):
        process_upload(db, staged, "cours.md")

    records = _records(db, "cours.md")
    assert [(r.id, r.status) for r in records] == [(first.id, "indexed")]
    assert not staged.exists()
    assert "Première" in (get_settings().upload_path / "cours.md").read_text(encoding="utf-8")


def test_failed_first_upload_leaves_one_failed_record(db, monkeypatch):
    monkeypatch.setattr(
        upload_service, "ingest_file", lambda *a, **k: (_ for _ in ()).throw(ValueError("vide"))
    )
    with pytest.raises(UploadError):
        process_upload(db, _stage("x.md", "x"), "x.md")
    with pytest.raises(UploadError):
        process_upload(db, _stage("y.md", "x"), "x.md")
    assert [r.status for r in _records(db, "x.md")] == ["failed"]


# ---------------------------------------------------------------- C2


def test_startup_marks_processing_records_as_failed(db):
    db.add_all(
        [
            DocumentRecord(filename="a.pdf", file_type=".pdf", status="processing"),
            DocumentRecord(filename="b.pdf", file_type=".pdf", status="indexed"),
        ]
    )
    db.commit()
    leftover = _stage("abandoned.pdf", "partial")
    assert upload_service.mark_interrupted_uploads(db) == 1
    assert {r.filename: r.status for r in db.query(DocumentRecord)} == {
        "a.pdf": "failed",
        "b.pdf": "indexed",
    }
    assert not leftover.exists()


# ---------------------------------------------------------------- C3


def test_failed_question_is_not_saved(db, monkeypatch):
    def boom(*_a, **_k):
        raise ConnectionError("Ollama is not running")

    monkeypatch.setattr(chat_service, "query", boom)
    with pytest.raises(ConnectionError):
        chat_service.ask_question(db, "s1", "Quel est le coefficient ?")
    assert db.query(ChatMessage).count() == 0


def test_question_is_saved_with_its_answer_in_order(db, monkeypatch):
    answer = RagAnswer(
        answer="4 [1]", sources=[SourceChunk("cat.pdf", 3, "Coefficient: 4", 0.9)]
    )
    monkeypatch.setattr(chat_service, "query", lambda q, history: answer)
    msg, _ = chat_service.ask_question(db, "s1", "Quel est le coefficient ?")
    history = chat_service.get_history(db, "s1")
    assert [(m.role, m.content) for m in history] == [
        ("user", "Quel est le coefficient ?"),
        ("assistant", "4 [1]"),
    ]
    assert history[1].id == msg.id


# ---------------------------------------------------------------- C5


def test_concurrent_uploads_of_the_same_name_are_serialized(db, monkeypatch):
    from sqlalchemy.orm import sessionmaker

    active, peak = [0], [0]
    real_ingest = upload_service.ingest_file
    guard = threading.Lock()

    def slow_ingest(path, **kw):
        with guard:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.2)
        try:
            return real_ingest(path, **kw)
        finally:
            with guard:
                active[0] -= 1

    monkeypatch.setattr(upload_service, "ingest_file", slow_ingest)
    make_session = sessionmaker(bind=db.get_bind())
    staged = [_stage(f"v{i}.md", f"# A\n\nVersion {i}.") for i in range(3)]
    errors = []

    def run(path):
        with make_session() as s:
            try:
                process_upload(s, path, "cours.md")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    threads = [threading.Thread(target=run, args=(p,)) for p in staged]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)

    assert errors == [] and peak[0] == 1
    assert len(_records(db, "cours.md")) == 1
    files = sorted(p.name for p in get_settings().upload_path.iterdir())
    assert files == ["cours.md"]  # every temporary file was moved or removed
    texts = [n.get_content() for n in engine.all_nodes({"file_name": "cours.md"})]
    assert len(texts) == 1  # only the last version is indexed


def test_save_upload_uses_unique_temporary_names(monkeypatch):
    import io

    from starlette.datastructures import UploadFile

    a, name_a = upload_service.save_upload(UploadFile(io.BytesIO(b"x"), filename="c.md"))
    b, name_b = upload_service.save_upload(UploadFile(io.BytesIO(b"y"), filename="c.md"))
    assert name_a == name_b == "c.md"
    assert a != b and a.name.startswith(upload_service.TEMP_PREFIX) and a.suffix == ".md"
