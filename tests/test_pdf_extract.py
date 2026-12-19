"""PDF extraction: tables (A5, B2), reading order (A6), normalization (B1), headings (C6)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag import pdf_extract
from app.rag.pdf_extract import _build_table, _column_order, _is_heading, normalize_text

HEADER = ["UE", "Matière", "Coef", "Crédits"]


# ---------------------------------------------------------------- A5 / B2 tables


def test_group_rows_label_the_rows_below_them():
    t = _build_table(
        [
            HEADER,
            ["Semestre 3", None, None, None],
            ["UEF1", "Compilation", "4", "6"],
            ["", "Réseaux", "3", "5"],
            ["Semestre 4", "", "", ""],
            ["UEF2", "Génie logiciel", "4", "6"],
        ],
        None,
        at_page_top=False,
    )
    assert t.header == [*HEADER, "Section"]
    assert t.base_header == HEADER
    assert t.rows == [
        ["UEF1", "Compilation", "4", "6", "Semestre 3"],
        ["UEF1", "Réseaux", "3", "5", "Semestre 3"],  # UE forward-filled
        ["UEF2", "Génie logiciel", "4", "6", "Semestre 4"],
    ]
    assert t.last_group == "Semestre 4"


def test_continuation_of_a_grouped_table_keeps_header_and_group():
    """A5: the Section column made len(prev_header) != ncols -> Col1..Col4 labels."""
    page1 = _build_table(
        [HEADER, ["Semestre 3", "", "", ""], ["UEF1", "Compilation", "4", "6"]],
        None,
        at_page_top=False,
    )
    page2 = _build_table(
        [["UEF1", "Systèmes d'exploitation", "3", "5"], ["UEM1", "Anglais", "1", "1"]],
        page1.base_header,
        at_page_top=True,
        prev_group=page1.last_group,
    )
    assert page2.header == [*HEADER, "Section"]
    assert not any(h.startswith("Col") for h in page2.header)
    assert page2.rows[0] == ["UEF1", "Systèmes d'exploitation", "3", "5", "Semestre 3"]
    assert page2.rows[1][-1] == "Semestre 3"


def test_continuation_can_switch_group():
    page2 = _build_table(
        [["Semestre 4", "", "", ""], ["UEF2", "Génie logiciel", "4", "6"]],
        HEADER,
        at_page_top=True,
        prev_group="Semestre 3",
    )
    assert page2.header[:4] == HEADER
    assert page2.rows == [["UEF2", "Génie logiciel", "4", "6", "Semestre 4"]]


def test_table_not_at_page_top_is_not_a_continuation():
    t = _build_table([["UEF1", "Compilation", "4", "6"]], HEADER, at_page_top=False)
    assert t.header == ["Col1", "Col2", "Col3", "Col4"]


def test_title_row_becomes_caption():
    t = _build_table(
        [["Semestre 3", "", "", ""], HEADER, ["UEF1", "Compilation", "4", "6"]],
        None,
        at_page_top=False,
    )
    assert t.caption == "Semestre 3"
    assert t.header == HEADER  # no Section column: the title is not a group row
    assert t.rows == [["UEF1", "Compilation", "4", "6"]]


def test_wrapped_course_name_in_another_column_is_not_a_group_label():
    t = _build_table(
        [
            HEADER,
            ["UEF1", "Programmation", "4", "6"],
            ["", "orientée objet", "", ""],
            ["", "Réseaux", "3", "5"],
        ],
        None,
        at_page_top=False,
    )
    assert t.header == HEADER
    assert t.rows == [
        ["UEF1", "Programmation orientée objet", "4", "6"],
        ["UEF1", "Réseaux", "3", "5"],
    ]


def test_wrapped_first_column_text_is_not_a_group_label():
    t = _build_table(
        [["Matière", "Coef"], ["Programmation", "4"], ["orientée objet", ""], ["Réseaux", "3"]],
        None,
        at_page_top=False,
    )
    assert t.header == ["Matière", "Coef"]
    assert t.rows == [["Programmation orientée objet", "4"], ["Réseaux", "3"]]


def test_forward_fill_only_in_leading_non_numeric_columns():
    t = _build_table(
        [HEADER, ["UEF1", "Compilation", "4", "6"], ["", "Réseaux", "", "5"]],
        None,
        at_page_top=False,
    )
    assert t.rows[1] == ["UEF1", "Réseaux", "", "5"]  # Coef never invented


def test_two_row_header_is_merged():
    t = _build_table(
        [
            ["Matière", "Volume horaire", "", "Coef"],
            ["", "Cours", "TD", ""],
            ["Compilation", "45", "30", "4"],
        ],
        None,
        at_page_top=False,
    )
    assert t.header == ["Matière", "Volume horaire Cours", "Volume horaire TD", "Coef"]


# ---------------------------------------------------------------- A6 reading order


def _blk(x0, y0, x1, text):
    return {
        "bbox": (x0, y0, x1, y0 + 12),
        "lines": [{"bbox": (x0, y0, x1, y0 + 12), "spans": [{"text": text}]}],
    }


def _texts(blocks):
    return [b["lines"][0]["spans"][0]["text"] for b in blocks]


def test_label_stays_next_to_its_value_on_a_single_column_page():
    blocks = [
        _blk(50, 100, 160, "Coefficient :"),
        _blk(400, 101, 410, "4"),
        _blk(50, 120, 160, "Crédits :"),
        _blk(400, 120, 410, "6"),
        _blk(50, 140, 560, "Objectifs : maîtriser les techniques de compilation."),
    ]
    assert _texts(_column_order(blocks, 612)) == [
        "Coefficient :",
        "4",
        "Crédits :",
        "6",
        "Objectifs : maîtriser les techniques de compilation.",
    ]


def test_real_two_column_page_reads_left_column_first():
    para = "Texte de colonne " * 6
    blocks = [
        _blk(50, 100, 290, "Gauche 1 " + para),
        _blk(320, 100, 560, "Droite 1 " + para),
        _blk(50, 200, 290, "Gauche 2 " + para),
        _blk(320, 200, 560, "Droite 2 " + para),
    ]
    order = [t.split()[0] + t.split()[1] for t in _texts(_column_order(blocks, 612))]
    assert order == ["Gauche1", "Gauche2", "Droite1", "Droite2"]


# ---------------------------------------------------------------- B1 normalization


def test_normalize_text_removes_invisibles_and_folds_presentation_forms():
    raw = "Pro\u00adgram\u200fme \u061cﺍﻟﻔﺼﻞ ﻛـــﺘﺎﺏ ﬁchier"
    assert normalize_text(raw) == "Programme الفصل كتاب fichier"


# ---------------------------------------------------------------- C6 headings


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Objectifs du cours", True),
        ("Introduction à la compilation", True),
        ("Coefficient : 4", False),  # label : value
        ("Volume horaire 45", False),  # ends with a digit
        ("Une ligne en gras bien trop longue pour être un titre ici", False),  # > 8 words
    ],
)
def test_bold_short_lines_become_headings_only_when_they_look_like_headings(text, expected):
    assert _is_heading(text, 10.0, [True], body_size=10.0) is expected


def test_heading_keywords_and_large_fonts_still_count():
    assert _is_heading("Semestre 3", 10.0, [False], body_size=10.0)  # keyword
    assert _is_heading("الفصل الأول", 10.0, [False], body_size=10.0)
    assert _is_heading("Compilation", 14.0, [False], body_size=10.0)  # large font
    assert not _is_heading("Compilation", 10.0, [False], body_size=10.0)


# ---------------------------------------------------------------- end to end


def _draw_table(page, top: float, rows: list[list[str]], fontfile: str | None) -> None:
    xs = [50, 120, 330, 400, 470]
    h = 20
    for r, row in enumerate(rows):
        y = top + r * h
        for c, cell in enumerate(row):
            page.draw_rect((xs[c], y, xs[c + 1], y + h), color=(0, 0, 0), width=0.7)
            if cell:
                kw = {"fontfile": fontfile, "fontname": "F0"} if fontfile else {}
                page.insert_text((xs[c] + 3, y + 14), cell, fontsize=9, **kw)


def _unicode_font() -> str | None:
    for f in (r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).exists():
            return f
    return None


def test_extract_pdf_table_continued_on_next_page(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    font = _unicode_font()
    doc = pymupdf.open()
    p1 = doc.new_page(width=612, height=792)
    kw = {"fontfile": font, "fontname": "F0"} if font else {}
    p1.insert_text((50, 60), "Programme de la licence", fontsize=11, **kw)
    _draw_table(
        p1,
        560,
        [
            ["UE", "Matiere", "Coef", "Credits"],
            ["Semestre 3", "", "", ""],
            ["UEF1", "Compilation", "4", "6"],
            ["UEF1", "Reseaux", "3", "5"],
        ],
        font,
    )
    p2 = doc.new_page(width=612, height=792)
    _draw_table(p2, 60, [["UEF2", "Bases de donnees", "3", "5"]], font)
    pdf = tmp_path / "catalogue.pdf"
    doc.save(pdf)
    doc.close()

    blocks = pdf_extract.extract_pdf(pdf)
    tables = [b for b in blocks if b.kind == "table"]
    assert len(tables) == 2
    assert tables[1].header == ["UE", "Matiere", "Coef", "Credits", "Section"]
    assert tables[1].rows == [["UEF2", "Bases de donnees", "3", "5", "Semestre 3"]]
    # table cells are not indexed a second time as prose
    prose = " ".join(b.text for b in blocks if b.kind != "table")
    assert "Compilation" not in prose and "Bases de donnees" not in prose
