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
        context_window=12288,
        temperature=0.0,
    )

    LlamaSettings.node_parser = SentenceSplitter(
        chunk_size =settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

def _get_chroma_client() -> chromadb.ClientAPI:
            global _chroma_client
            if _chroma_client is None:
                    settings = get_settings()
                    _chroma_client = chromadb.PersistentClient(path=str(settings.chroma_path))
            return _chroma_client
        
        
def get_vector_store() -> ChromaVectorStore:
            """Return the ChromaDB-backed vector store for the configured collection."""
            settings = get_settings()
            client = _get_chroma_client()
            collection = client.get_or_create_collection(settings.chroma_collection_name)
            return ChromaVectorStore(chroma_collection=collection)
        
        
def get_index() -> VectorStoreIndex:
            """Return (and lazily create) the singleton VectorStoreIndex bound to ChromaDB."""
            global _index
            with _lock:
                if _index is None:
                    vector_store = get_vector_store()
                    storage_context = StorageContext.from_defaults(vector_store=vector_store)
                    _index = VectorStoreIndex.from_vector_store(
                        vector_store=vector_store, storage_context=storage_context
                    )
                    logger.info("Loaded VectorStoreIndex from persisted ChromaDB collection")
            return _index
        
        
def reset_index_cache() -> None:
            """Reset the in-memory index singleton (does not delete persisted data)."""
            global _index
            with _lock:
                _index = None
        

def collection_count() -> int:
            """Number of vectors currently stored in the collection."""
            settings = get_settings()
            client = _get_chroma_client()
            collection = client.get_or_create_collection(settings.chroma_collection_name)
            return collection.count()
        
        
def uploaded_documents_dir() -> Path:
            return get_settings().upload_path