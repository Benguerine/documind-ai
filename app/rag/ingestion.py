"""Ingestion pipeline: structured extraction -> section-aware chunking -> embed -> index.

  * Chunks follow document sections, not page boundaries, and every chunk carries
    its section path ("Licence Informatique > Semestre 3 > Compilation") so that a
    continuation chunk is still retrievable by the course/section name.
  * Table rows carry their section path and caption, and each table is also stored
    as Markdown parts (header repeated) for "list all ..." questions.
  * Re-uploading a file is crash-safe: chunk ids contain the SHA-256 of the file, the
    new chunks are embedded and inserted first, and the old ones are deleted only
    after that succeeded.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

from app.config import get_settings
from app.config.logging import logger
from app.rag.engine import (
    delete_chunk_ids,
    embed_nodes_for_ingestion,
    file_chunk_ids,
    get_index,
    invalidate_bm25,
)
from app.rag.pdf_extract import Block, extract_pdf, normalize_text

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# Metadata the LLM/embedder never needs to see (it would only burn tokens)
_HIDDEN_FROM_EMBED = [
    "page_start",
    "page_end",
    "page_label",
    "section_id",
    "chunk_type",
    "chunk_index",
    "file_name",
]
_HIDDEN_FROM_LLM = ["section_id", "chunk_type", "chunk_index", "page_start", "page_end"]


@dataclass(slots=True)
class IngestionResult:
    filename: str
    num_chunks: int
    status: str


def validate_extension(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return suffix


# --------------------------------------------------------------------------- chunk builders


def chunk_id(file_name: str, file_hash: str, idx: int) -> str:
    """Deterministic id that changes whenever the file content changes. Chroma's add()
    silently ignores ids that already exist, so a changed file must get new ids."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_name}:{file_hash}:{idx}"))


def _node(text: str, file_name: str, file_hash: str, meta: dict, idx: int) -> TextNode:
    node_id = chunk_id(file_name, file_hash, idx)
    return TextNode(
        id_=node_id,
        text=text,
        metadata={"file_name": file_name, "chunk_index": idx, **meta},
        excluded_embed_metadata_keys=list(_HIDDEN_FROM_EMBED),
        excluded_llm_metadata_keys=list(_HIDDEN_FROM_LLM),
    )


def _section_id(file_name: str, path: list[str], seq: int) -> str:
    return hashlib.sha1(f"{file_name}|{seq}|{' > '.join(path)}".encode()).hexdigest()[:16]


def _table_to_markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def chunk_blocks(blocks: list[Block], file_name: str, file_hash: str = "") -> list[TextNode]:
    """Turn ordered extraction blocks into section-aware nodes."""
    settings = get_settings()
    splitter = SentenceSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    title = Path(file_name).stem
    nodes: list[TextNode] = []
    heading_stack: list[tuple[int, str]] = []
    section_seq = 0
    buf: list[tuple[int, str]] = []  # (page, text) pieces of the current section
    seen: set[str] = set()

    def path() -> list[str]:
        return [title] + [h for _, h in heading_stack]

    def add(text: str, meta: dict) -> None:
        key = hashlib.sha1(text.encode()).hexdigest()
        if key in seen:
            return
        seen.add(key)
        nodes.append(_node(text, file_name, file_hash, meta, len(nodes)))

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        # Track which page each character range came from so chunks spanning a
        # page break still report correct page numbers.
        body, offsets = "", []
        for page, text in buf:
            offsets.append((len(body), page))
            body += text + "\n\n"
        sec_path = " > ".join(path())
        sid = _section_id(file_name, path(), section_seq)
        for sub in splitter.get_nodes_from_documents([Document(text=body.strip())]):
            start = sub.start_char_idx or 0
            end = sub.end_char_idx or start
            pages = [p for off, p in offsets if off <= end] or [buf[0][0]]
            p_start = max([p for off, p in offsets if off <= start] or [pages[0]])
            add(
                sub.get_content(),
                {
                    "section_path": sec_path,
                    "section_id": sid,
                    "page_label": str(p_start),
                    "page_start": p_start,
                    "page_end": pages[-1],
                    "chunk_type": "text",
                },
            )
        buf = []

    for blk in blocks:
        if blk.kind == "heading":
            flush()
            section_seq += 1
            while heading_stack and heading_stack[-1][0] >= blk.level:
                heading_stack.pop()
            heading_stack.append((blk.level, blk.text))
        elif blk.kind == "text":
            buf.append((blk.page, blk.text))
        elif blk.kind == "table" and blk.header and blk.rows:
            flush()
            sec_path = " > ".join(path())
            sid = _section_id(file_name, path(), section_seq)
            base = {
                "section_path": sec_path,
                "section_id": sid,
                "page_label": str(blk.page),
                "page_start": blk.page,
                "page_end": blk.page,
            }
            caption = f"{blk.caption}\n" if blk.caption and blk.caption not in sec_path else ""
            # 1) one node per row, labeled values (precise lookups)
            for row in blk.rows:
                pairs = [f"{h}: {v}" for h, v in zip(blk.header, row, strict=False) if v]
                if pairs:
                    add(caption + "\n".join(pairs), {**base, "chunk_type": "table_row"})
            # 2) the whole table (list / compare questions), split if large, header repeated
            # 8 rows by default: a part must fit in the reranker's 512 tokens, or its
            # last rows are truncated away before scoring.
            rows_per_part = max(1, settings.table_rows_per_chunk)
            for i in range(0, len(blk.rows), rows_per_part):
                md = _table_to_markdown(blk.header, blk.rows[i : i + rows_per_part])
                add(caption + md, {**base, "chunk_type": "table"})
    flush()
    return nodes


# --------------------------------------------------------------------------- loaders


_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# Word heading styles: "Heading1", "Titre1", "Title", "Titre", ...
_DOCX_HEADING = re.compile(r"^(heading|titre|title)\s*(\d?)$", re.IGNORECASE)


def _read_text_file(file_path: Path) -> str:
    raw = file_path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")  # old Windows "ANSI" files
    # Windows files use CRLF: without this, "\r\n\r\n" is not a paragraph break and
    # a whole Markdown file starting with "# Title" became one heading (zero chunks).
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _text_blocks(text: str) -> list[Block]:
    """TXT/MD: paragraphs, Markdown '#' lines become headings."""
    blocks: list[Block] = []
    for para in _PARAGRAPH_BREAK.split(text):
        para = normalize_text(para)
        if not para:
            continue
        first, _, rest = para.partition("\n")
        if first.startswith("#"):
            level = len(first) - len(first.lstrip("#"))
            blocks.append(Block("heading", 1, first.lstrip("# ").strip(), level=level))
            if rest.strip():
                blocks.append(Block("text", 1, rest.strip()))
        else:
            blocks.append(Block("text", 1, para))
    return blocks


def _docx_blocks(file_path: Path) -> list[Block]:
    """DOCX with the standard library: paragraphs, Word heading styles, tables."""
    import zipfile
    from xml.etree import ElementTree

    try:
        with zipfile.ZipFile(file_path) as zf:
            root = ElementTree.fromstring(zf.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError(f"{file_path.name} is not a valid .docx file") from exc

    def text_of(el) -> str:
        return normalize_text("".join(t.text or "" for t in el.iter(f"{_W}t")))

    blocks: list[Block] = []
    body = root.find(f"{_W}body")
    for el in body if body is not None else []:
        if el.tag == f"{_W}p":
            text = text_of(el)
            if not text:
                continue
            style = el.find(f"{_W}pPr/{_W}pStyle")
            match = _DOCX_HEADING.match(style.get(f"{_W}val", "")) if style is not None else None
            if match:
                level = int(match.group(2) or 1)
                blocks.append(Block("heading", 1, text, level=level))
            else:
                blocks.append(Block("text", 1, text))
        elif el.tag == f"{_W}tbl":
            rows = [
                [text_of(cell) for cell in tr.findall(f"{_W}tc")] for tr in el.iter(f"{_W}tr")
            ]
            rows = [r for r in rows if any(r)]
            if len(rows) >= 2:
                ncols = max(len(r) for r in rows)
                rows = [r + [""] * (ncols - len(r)) for r in rows]
                header = [h or f"Col{i + 1}" for i, h in enumerate(rows[0])]
                blocks.append(Block("table", 1, header=header, rows=rows[1:]))
    return blocks


def _load_generic(file_path: Path) -> list[Block]:
    if file_path.suffix.lower() == ".docx":
        return _docx_blocks(file_path)
    return _text_blocks(_read_text_file(file_path))


def file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_nodes(
    file_path: Path, file_name: str | None = None, file_hash: str = ""
) -> list[TextNode]:
    settings = get_settings()
    file_name = file_name or file_path.name
    if file_path.suffix.lower() == ".pdf":
        blocks = extract_pdf(file_path, enable_ocr=settings.enable_ocr)
    else:
        blocks = _load_generic(file_path)
    nodes = chunk_blocks(blocks, file_name, file_hash) if blocks else []
    if not nodes:
        raise ValueError(
            f"No text could be extracted from {file_name}. "
            "If it is a scanned PDF, enable OCR (ENABLE_OCR=true, requires Tesseract)."
        )
    return nodes


def ingest_file(
    file_path: Path, index: VectorStoreIndex | None = None, file_name: str | None = None
) -> IngestionResult:
    """Index a file, replacing any previous version of it without a window of data loss.

    file_name is the document's name in the index (defaults to file_path.name); the
    upload service passes it because it ingests from a temporary file.
    """
    file_name = file_name or file_path.name
    target_index = index or get_index()
    logger.info("Ingesting document: {}", file_name)
    file_hash = file_sha256(file_path)
    nodes = load_nodes(file_path, file_name, file_hash)

    old_ids = set(file_chunk_ids(file_name))
    new_ids = [n.node_id for n in nodes]
    added = [i for i in new_ids if i not in old_ids]

    # 1) embed (GPU copy or CPU) - a failure here changes nothing in the index
    embed_nodes_for_ingestion(nodes)
    # 2) insert; roll back a partial insert so the old version stays intact
    try:
        target_index.insert_nodes(nodes)
    except Exception:
        try:
            delete_chunk_ids(added)
        except Exception as cleanup_exc:  # noqa: BLE001
            logger.error("Rollback of {} failed: {}", file_name, cleanup_exc)
        raise
    # 3) only now drop chunks of the previous version
    stale = old_ids.difference(new_ids)
    if stale:
        delete_chunk_ids(stale)
        logger.info("Removed {} stale chunks of {}", len(stale), file_name)
    invalidate_bm25()

    by_type: dict[str, int] = {}
    for n in nodes:
        by_type[n.metadata["chunk_type"]] = by_type.get(n.metadata["chunk_type"], 0) + 1
    logger.info("Ingested {} chunks from {} ({})", len(nodes), file_name, by_type)
    return IngestionResult(filename=file_name, num_chunks=len(nodes), status="indexed")
