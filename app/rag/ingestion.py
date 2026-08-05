"""Ingestion pipeline: load documents (with table-aware PDF extraction), chunk, embed, and index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF — reliable prose text extraction, handles mixed-script/complex PDFs
import pdfplumber  # table-aware extraction — one Document per table row, avoids row-blending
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


def load_pdf_with_tables(file_path: Path) -> list[Document]:
    """Load a PDF using PyMuPDF for prose text and pdfplumber for tables.

    Each table row becomes its own Document (formatted as "Header: Value"
    pairs, with the column header repeated per row) so that retrieval and
    the LLM can never accidentally blend values from a neighboring row —
    e.g. asking about "Compilation" won't pull in the Coeff/Crédits from
    the adjacent "Architecture et administration des BDD" row.
    """
    documents: list[Document] = []

    with pdfplumber.open(file_path) as pdf:
        pymupdf_doc = fitz.open(file_path)
        try:
            for page_num, (plumber_page, mupdf_page) in enumerate(
                zip(pdf.pages, pymupdf_doc, strict=True), start=1
            ):
                # Prose text for this page (paragraphs, objectives, syllabus content, etc.)
                prose_text = mupdf_page.get_text().strip()
                if prose_text:
                    documents.append(
                        Document(
                            text=prose_text,
                            metadata={
                                "file_name": file_path.name,
                                "page_label": str(page_num),
                            },
                        )
                    )

                # Tables on this page: one Document per row, header repeated for context.
                for table in plumber_page.extract_tables():
                    if not table or len(table) < 2:
                        continue

                    header = [(cell or "").strip() for cell in table[0]]

                    for row in table[1:]:
                        row = [(cell or "").strip() for cell in row]
                        if not any(row):
                            continue

                        row_text = "\n".join(
                            f"{h}: {v}"
                            for h, v in zip(header, row, strict=False)
                            if h and v
                        )
                        if not row_text.strip():
                            continue

                        documents.append(
                            Document(
                                text=row_text,
                                metadata={
                                    "file_name": file_path.name,
                                    "page_label": str(page_num),
                                },
                            )
                        )
        finally:
            pymupdf_doc.close()

    return documents


def load_document(file_path: Path) -> list[Document]:
    """Load a single document from disk: table-aware extraction for PDFs,
    LlamaIndex's SimpleDirectoryReader for everything else (.docx, .txt, .md)."""
    if file_path.suffix.lower() == ".pdf":
        return load_pdf_with_tables(file_path)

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