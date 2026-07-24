""""

"""

from __future__ import annotations
from pathlib import Path
from threading import Lock

import chromadb
from llama_index.core import (
    Settings as LlamaSettings,

)

from llama_index.core import (
    StorageContext,
    VectorStoreIndex,
)

from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from app.config import get_settings
from app.config.logging import logger


_lock = Lock()
_index : VectorStoreIndex | None = None
_chroma_client: chromadb.ClientAPI | None = None


def configure_llama_index() -> None:

    settings = get_settings()

    logger.info("Configuring embedding model: {}", settings.embedding_model)
    LlamaSettings.embed_model = HuggingFaceEmbedding(model_name=settings.embedding_model)

    logger.info("Configuring Ollama LLM: {} @ {}", settings.ollama_model, settings.ollama_base_url)
    LlamaSettings.llm = Ollama(
        model=settings.ollama_model,
        base_url =settings.ollama_base_url,
        request_timeout=settings.ollama_request_timeout,
    )

    LlamaSettings.node_parser = SentenceSplitter(
        chunk_size =settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    def _get_chroma_client() -> chromadb.ClientAPI:
        global _chroma_client