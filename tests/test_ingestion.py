"""Ingestion: crash-safe re-upload (A1), chunk limits (B3)."""

from __future__ import annotations

import pytest

from app.rag import engine, ingestion
from app.rag.pdf_extract import Block


def _texts(file_name: str) -> list[str]:
    return [n.get_content() for n in engine.all_nodes({"file_name": file_name})]


def test_reupload_whose_embedding_fails_keeps_old_chunks(write_file, monkeypatch):
    path = write_file("cours.md", "# Compilation\n\nAncienne version du cours de compilation.")
    first = ingestion.ingest_file(path)
    old_ids = set(engine.file_chunk_ids("cours.md"))
    assert first.num_chunks >= 1 and old_ids

    path.write_text("# Compilation\n\nNouvelle version, jamais indexée.", encoding="utf-8")

    def boom(_nodes):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(ingestion, "embed_nodes_for_ingestion", boom)
    with pytest.raises(RuntimeError):
        ingestion.ingest_file(path)

    assert set(engine.file_chunk_ids("cours.md")) == old_ids
    assert any("Ancienne version" in t for t in _texts("cours.md"))


def test_reupload_whose_insert_fails_rolls_back_partial_insert(write_file, monkeypatch):
    path = write_file("cours.md", "# A\n\nVersion un.")
    ingestion.ingest_file(path)
    old_ids = set(engine.file_chunk_ids("cours.md"))

    path.write_text("# A\n\nVersion deux.\n\n# B\n\nUne autre section.", encoding="utf-8")
    index = engine.get_index()
    real_insert = index.insert_nodes

    def partial_insert(nodes, **kw):
        real_insert(nodes[:1], **kw)  # half done, then crash
        raise RuntimeError("disk full")

    monkeypatch.setattr(index, "insert_nodes", partial_insert)
    with pytest.raises(RuntimeError):
        ingestion.ingest_file(path, index=index)

    assert set(engine.file_chunk_ids("cours.md")) == old_ids


def test_changed_reupload_replaces_old_text(write_file):
    path = write_file("cours.md", "# Compilation\n\nAncienne version du cours.")
    ingestion.ingest_file(path)
    path.write_text("# Compilation\n\nNouvelle version du cours.", encoding="utf-8")
    ingestion.ingest_file(path)

    texts = _texts("cours.md")
    assert any("Nouvelle version" in t for t in texts)
    assert not any("Ancienne version" in t for t in texts)


def test_identical_reupload_keeps_the_same_chunks(write_file):
    path = write_file("cours.md", "# A\n\nMême contenu.")
    ingestion.ingest_file(path)
    ids = set(engine.file_chunk_ids("cours.md"))
    ingestion.ingest_file(path)
    assert set(engine.file_chunk_ids("cours.md")) == ids


def test_chunk_ids_depend_on_file_hash():
    a = ingestion.chunk_id("x.pdf", "hash1", 0)
    assert a == ingestion.chunk_id("x.pdf", "hash1", 0)
    assert a != ingestion.chunk_id("x.pdf", "hash2", 0)


def test_ingest_embeds_nodes_before_insert(write_file, monkeypatch):
    """insert_nodes() must receive nodes that already carry their embedding."""
    path = write_file("doc.txt", "Du texte à indexer.")
    seen = []
    index = engine.get_index()
    real_insert = index.insert_nodes

    def spy(nodes, **kw):
        seen.extend(n.embedding is not None for n in nodes)
        real_insert(nodes, **kw)

    monkeypatch.setattr(index, "insert_nodes", spy)
    ingestion.ingest_file(path, index=index)
    assert seen and all(seen)


# ---------------------------------------------------------------- B3


def test_file_with_zero_chunks_is_rejected(write_file):
    path = write_file("vide.md", "# Seulement un titre")
    with pytest.raises(ValueError, match="No text could be extracted"):
        ingestion.ingest_file(path)
    assert engine.file_chunk_ids("vide.md") == []


def test_table_chunks_hold_at_most_8_rows():
    rows = [[f"Matière {i}", str(i % 5 + 1)] for i in range(20)]
    blocks = [Block("table", 1, header=["Matière", "Coef"], rows=rows)]
    nodes = ingestion.chunk_blocks(blocks, "cat.pdf", "h")
    tables = [n for n in nodes if n.metadata["chunk_type"] == "table"]
    assert [n.get_content().count("| Matière ") for n in tables] == [9, 9, 5]  # header + rows
    assert all(n.get_content().startswith("| Matière | Coef |") for n in tables)
    assert len([n for n in nodes if n.metadata["chunk_type"] == "table_row"]) == 20


def test_text_chunks_carry_section_metadata():
    blocks = [
        Block("heading", 1, "Semestre 3", level=1),
        Block("text", 1, "Le semestre 3 comporte six modules."),
        Block("text", 2, "Suite sur la page deux."),
    ]
    node = ingestion.chunk_blocks(blocks, "cat.pdf", "h")[0]
    assert node.metadata["section_path"] == "cat > Semestre 3"
    assert node.metadata["section_id"]
    assert (node.metadata["page_start"], node.metadata["page_end"]) == (1, 2)


def test_crlf_markdown_is_split_into_heading_and_text(tmp_path):
    """Windows line endings: the whole file used to become one heading (zero chunks)."""
    path = tmp_path / "notes.md"
    path.write_bytes(b"# Compilation\r\n\r\nLe cours de compilation.\r\n")
    nodes = ingestion.load_nodes(path)
    assert [n.get_content() for n in nodes] == ["Le cours de compilation."]
    assert nodes[0].metadata["section_path"] == "notes > Compilation"


def _make_docx(path, body_xml: str) -> None:
    import zipfile

    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    with zipfile.ZipFile(path, "w") as zf:
        xml = f"<w:document {ns}><w:body>{body_xml}</w:body></w:document>"
        zf.writestr("word/document.xml", xml)


def test_docx_headings_paragraphs_and_tables(tmp_path):
    """DOCX used to be read as raw zip bytes when llama-index-readers-file is missing."""
    p = lambda text, style="": (  # noqa: E731
        f'<w:p>{f"<w:pPr><w:pStyle w:val=\"{style}\"/></w:pPr>" if style else ""}'
        f"<w:r><w:t>{text}</w:t></w:r></w:p>"
    )
    cell = lambda text: f"<w:tc>{p(text)}</w:tc>"  # noqa: E731
    row = lambda *cells: "<w:tr>" + "".join(cell(c) for c in cells) + "</w:tr>"  # noqa: E731
    path = tmp_path / "syllabus.docx"
    _make_docx(
        path,
        p("Semestre 3", "Heading1")
        + p("Présentation du semestre.")
        + f"<w:tbl>{row('Matière', 'Coefficient')}{row('Compilation', '4')}</w:tbl>",
    )
    nodes = ingestion.load_nodes(path)
    texts = [n.get_content() for n in nodes]
    assert "Présentation du semestre." in texts
    assert "Matière: Compilation\nCoefficient: 4" in texts
    assert all(n.metadata["section_path"] == "syllabus > Semestre 3" for n in nodes)


def test_invalid_docx_is_rejected_clearly(tmp_path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="not a valid .docx"):
        ingestion.load_nodes(path)
