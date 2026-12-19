"""Shared pytest fixtures for DocuMind AI tests.

Every test runs offline: MockEmbedding / MockLLM, temporary folders for Chroma,
SQLite, uploads and logs, no GPU, no model download, and the developer's .env is
never read.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Must happen before any `app` import: app.database.session builds its engine at import.
_SESSION_DIR = Path(tempfile.mkdtemp(prefix="documind-tests-"))
os.environ.update(
    {
        "SQLITE_DB_PATH": str(_SESSION_DIR / "app.db"),
        "CHROMA_PERSIST_DIR": str(_SESSION_DIR / "chroma"),
        "UPLOAD_DIR": str(_SESSION_DIR / "uploads"),
        "LOG_DIR": str(_SESSION_DIR / "log"),
        "INGEST_ON_GPU": "false",
        "USE_RERANKING": "false",
        "ENABLE_OCR": "false",
        "HF_HUB_OFFLINE": "1",
        "ANONYMIZED_TELEMETRY": "False",
    }
)

import pytest  # noqa: E402
from llama_index.core import MockEmbedding  # noqa: E402
from llama_index.core import Settings as LlamaSettings  # noqa: E402
from llama_index.core.llms import MockLLM  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from app.config import settings as settings_module  # noqa: E402

ORIGINAL_ENV_FILE = settings_module.Settings.model_config["env_file"]
settings_module.Settings.model_config["env_file"] = None  # never read the real .env

from app.database.models import Base  # noqa: E402
from app.rag import engine  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Fresh settings, Chroma, uploads and logs for every test."""
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "log"))
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "documind_test")
    settings_module.get_settings.cache_clear()
    engine.reset_index_cache()
    monkeypatch.setattr(engine, "_reranker", None)
    LlamaSettings.embed_model = MockEmbedding(embed_dim=8)
    LlamaSettings.llm = MockLLM()
    yield tmp_path
    engine.reset_index_cache()
    settings_module.get_settings.cache_clear()


@pytest.fixture
def db(tmp_path: Path):
    """A SQLAlchemy session on a temporary SQLite file."""
    eng = create_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    Base.metadata.create_all(eng)
    session = sessionmaker(bind=eng, autoflush=False)()
    try:
        yield session
    finally:
        session.close()
        eng.dispose()


@pytest.fixture
def write_file(tmp_path: Path):
    """Write a text document into a temporary folder and return its path."""

    def _write(name: str, text: str) -> Path:
        path = tmp_path / "src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    return _write
