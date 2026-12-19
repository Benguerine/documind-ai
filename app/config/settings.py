"""Application settings."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# The project folder (the one holding pyproject.toml). Every relative path in the
# settings is resolved against it, so the app finds .env, chroma_db, app.db, the
# uploads and the log the same way whatever the current working directory is.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value: str | Path) -> Path:
    """Absolute path for a setting: relative values are taken from the project folder."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


class Settings(BaseSettings):
    """Application settings loaded from the project's .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Application
    app_name: str = "DocuMind AI"
    log_level: str = "INFO"
    log_dir: str = "./log"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    # Multilingual (FR/AR/EN) 4B model, ~2.5-3.4 GB at Q4_K_M: leaves VRAM for the
    # KV cache and the reranker. Same footprint: "qwen3:4b-instruct-2507-q4_K_M".
    ollama_model: str = "qwen3.5:4b"
    ollama_request_timeout: float = 180.0
    llm_context_window: int = 8192  # num_ctx
    llm_max_output_tokens: int = 1024

    # Embeddings (multilingual)
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_query_instruction: str = (
        "Instruct: Given a user question, retrieve document passages that answer it\nQuery: "
    )
    embedding_max_length: int = 1024
    # "cuda": one fp16 embedder (~1.2 GB) stays on the GPU next to the LLM and reranker and
    # serves both questions and uploads (falls back to the CPU when CUDA is missing).
    # Fits in 6 GB with the text-only LLM (see README, "Everything on a 6 GB GPU").
    embedding_device: str = "cuda"
    # Only used when embedding_device is "cpu": embed uploads with a temporary fp16 GPU
    # copy (the LLM is unloaded first), then free it. Falls back to the CPU on GPU errors.
    ingest_on_gpu: bool = True

    # Reranker (multilingual cross-encoder)
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cuda"
    reranker_max_length: int = 512
    # Refuse without calling the LLM when the BEST reranked passage scores below this
    # probability. Calibrate with scripts/eval_retrieval.py.
    rerank_threshold: float = 0.1

    # ChromaDB
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "documind_v2"

    # SQLite
    sqlite_db_path: str = "./app.db"

    # Storage
    upload_dir: str = "./uploaded_documents"
    max_upload_size_mb: int = 50

    # RAG
    chunk_size: int = 400  # tokens; section-aware, so chunks rarely mix topics
    chunk_overlap: int = 60
    table_rows_per_chunk: int = 8  # keeps a Markdown table chunk under the reranker's 512 tokens
    retrieval_candidates: int = 20  # per retriever (dense and BM25), before reranking
    context_token_budget: int = 5000  # excerpts sent to the LLM; must fit in llm_context_window
    use_hybrid_search: bool = True
    use_reranking: bool = True
    enable_ocr: bool = False  # needs Tesseract with fra+ara+eng language packs
    history_turns: int = 3

    @property
    def upload_path(self) -> Path:
        path = resolve_path(self.upload_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def chroma_path(self) -> Path:
        path = resolve_path(self.chroma_persist_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def log_path(self) -> Path:
        path = resolve_path(self.log_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def sqlite_url(self) -> str:
        path = resolve_path(self.sqlite_db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path.as_posix()}"


@lru_cache
def get_settings() -> Settings:
    """Return a cached settings instance."""
    return Settings()
