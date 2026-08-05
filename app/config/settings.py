"""

"""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Application
    app_name: str = "DocuMind AI"
    app_env: str = "development"
    log_level: str = "INFO"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_request_timeout: float = 120.0

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # ChromaDB
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "documind_documents"

    # SQLite
    sqlite_db_path: str = "./app.db"

    # Storage
    upload_dir: str = "./uploaded_documents"
    max_upload_size_mb: int = 50

    # RAG
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    use_hybrid_search: bool = True
    use_reranking: bool = False

    # Frontend
    api_base_url: str = "http://localhost:8000"

    @property
    def upload_path(self) -> Path:
        path = Path(self.upload_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def chroma_path(self) -> Path:
        path = Path(self.chroma_persist_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def sqlite_url(self) -> str:
        return f"sqlite:///{self.sqlite_db_path}"

@lru_cache
def get_settings() -> Settings:
    """Return a cached settings instance"""
    return Settings()