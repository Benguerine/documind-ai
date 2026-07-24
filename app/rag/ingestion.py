"""Ingestion pipeline: load documents with LlamaIndex readers, chunk, embed, and index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.readers.file.base import SimpleDirectoryReader

from app.config import get_settings
from app.config.logging import logger
from app.rag.engine import get_index

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@dataclass(slots=True)
class IngestionResult:
    filename: str
    num_chunks: int
    status: str


def validate_extension(filename: str) -> str:
    """Validate the uploaded file has a supported extension, returning it lowercased."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return suffix


def load_document(file_path: Path) -> list[Document]:
    """Load a single document from disk using LlamaIndex's SimpleDirectoryReader."""
    reader = SimpleDirectoryReader(input_files=[str(file_path)])
    documents = reader.load_data()
    for doc in documents:
        doc.metadata["file_name"] = file_path.name
    return documents


def ingest_file(file_path: Path, index: VectorStoreIndex | None = None) -> IngestionResult:
    """Ingest a single file into the vector index: load -> chunk -> embed -> store."""
    settings = get_settings()
    target_index = index or get_index()

    logger.info("Ingesting document: {}", file_path.name)
    documents = load_document(file_path)

    splitter = SentenceSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    nodes = splitter.get_nodes_from_documents(documents)

    for node in nodes:
        node.metadata.setdefault("file_name", file_path.name)

    target_index.insert_nodes(nodes)
    logger.info("Ingested {} chunks from {}", len(nodes), file_path.name)

    return IngestionResult(filename=file_path.name, num_chunks=len(nodes), status="indexed")
