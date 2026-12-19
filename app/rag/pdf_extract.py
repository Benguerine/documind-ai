"""Layout-aware PDF extraction.

Fixes over the original loader:
  * Table regions are masked out of the prose text, so table values are no longer
    indexed twice (once as unlabeled number runs, once as labeled rows).
  * Tables continued on the next page reuse the previous header instead of
    consuming their first data row as a header.
  * Merged / spanned cells in leading (grouping) columns are forward-filled.
  * Reading order handles two-column layouts.
  * Repeated page headers/footers are removed.
  * Unicode is normalized (Arabic presentation forms, ligatures, soft hyphens, tatweel).
  * Headings are detected from font size/weight so every chunk can carry its section path.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
import pymupdf

# data model


@dataclass(slots=True)
class Block:
    kind: str  # "heading" | "text" | "table"
    page: int
    text: str = ""
    level: int = 0  # heading level, 1 = largest
    header: list[str] | None = None  # tables only
    rows: list[list[str]] | None = None  # tables only
    caption: str = ""  # tables only: short line right above the table
    font_size: float = 0.0  # headings only, used to rank levels


#  normalization

_INVISIBLES = re.compile(r"[\u00ad\u061c\u200b\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n([a-zà-ÿ])")
_SPACES = re.compile(r"[ \t\u00a0\u2009\u202f]+")
_HEADING_WORDS = re.compile(
    r"^(chapitre|chapter|partie|part|section|semestre|semester|unit[ée]|module|annexe|"
    r"objectifs?|contenu|programme|الفصل|السداسي|المحور|الوحدة)\b",
    re.IGNORECASE,
)
_NUMERIC = re.compile(r"^[\d\s.,/%:+-]+$")
_LABEL_VALUE = re.compile(r"\S\s*:\s*\S")  # "Coefficient : 4", "Durée: 2h"


def normalize_text(text: str) -> str:
    """Normalize extracted text without changing its meaning."""
    # NFKC folds Arabic presentation forms (U+FB50-U+FEFF) to base letters and
    # splits ligatures such as "ﬁ" -> "fi", so queries typed normally can match.
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLES.sub("", text)
    text = text.replace("\u0640", "")  # Arabic tatweel (kashida) is purely visual
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SPACES.sub(" ", text)
    return "\n".join(line.strip() for line in text.split("\n") if line.strip())


def _clean_cell(cell: str | None) -> str:
    return normalize_text(cell or "").replace("\n", " ").strip()


def _is_numeric(value: str) -> bool:
    return bool(value) and bool(_NUMERIC.match(value))


# helpers


def _inside(bbox: tuple[float, float, float, float], boxes: list[tuple]) -> bool:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return any(b[0] - 2 <= cx <= b[2] + 2 and b[1] - 2 <= cy <= b[3] + 2 for b in boxes)


def _boilerplate_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.lower()).strip()


def _find_repeated_margins(doc: pymupdf.Document, margin: float = 0.08) -> set[str]:
    """Lines that appear in the top/bottom margin of many pages (headers, footers, page numbers)."""
    counts: Counter[str] = Counter()
    for page in doc:
        h = page.rect.height
        seen: set[str] = set()
        for _x0, y0, _x1, y1, text, *_ in page.get_text("blocks"):
            if y1 < h * margin or y0 > h * (1 - margin):
                for line in text.splitlines():
                    key = _boilerplate_key(line)
                    if key:
                        seen.add(key)
        counts.update(seen)
    threshold = max(3, int(0.4 * doc.page_count))
    return {k for k, c in counts.items() if c >= threshold}


def _block_text_len(b: dict) -> int:
    return sum(len(s["text"].strip()) for line in b.get("lines", []) for s in line["spans"])


def _line_order(blocks: list[dict], tolerance: float = 3.0) -> list[dict]:
    """Single-column reading order: top to bottom by line, then left to right, so a
    label ("Coefficient :") stays next to its value ("4") printed further right."""
    ordered: list[dict] = []
    line: list[dict] = []
    line_y = None
    for b in sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0])):
        if line_y is not None and b["bbox"][1] - line_y > tolerance:
            ordered.extend(sorted(line, key=lambda b: b["bbox"][0]))
            line = []
            line_y = None
        if line_y is None:
            line_y = b["bbox"][1]
        line.append(b)
    ordered.extend(sorted(line, key=lambda b: b["bbox"][0]))
    return ordered


def _is_two_column(blocks: list[dict], mid: float) -> bool:
    """A page really has two columns only if both halves hold a real share of the text."""
    if len(blocks) < 3:
        return False
    total = sum(_block_text_len(b) for b in blocks)
    left = sum(_block_text_len(b) for b in blocks if b["bbox"][2] <= mid + 10)
    right = sum(_block_text_len(b) for b in blocks if b["bbox"][0] >= mid - 10)
    return total > 0 and left >= 0.25 * total and right >= 0.25 * total


def _column_order(blocks: list[dict], page_width: float) -> list[dict]:
    """Two-column pages: full-width blocks act as separators; between separators, the
    whole left column is read before the right column. Other pages: line order."""
    mid = page_width / 2
    if not _is_two_column(blocks, mid):
        return _line_order(blocks)
    ordered: list[dict] = []
    left: list[dict] = []
    right: list[dict] = []

    def flush() -> None:
        ordered.extend(sorted(left, key=lambda b: b["bbox"][1]))
        ordered.extend(sorted(right, key=lambda b: b["bbox"][1]))
        left.clear()
        right.clear()

    for b in sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0])):
        x0, _, x1, _ = b["bbox"]
        if x0 < mid - 10 and x1 > mid + 10:  # spans the gutter -> full width
            flush()
            ordered.append(b)
        elif x1 <= mid + 10:
            left.append(b)
        else:
            right.append(b)
    flush()
    return ordered


def _body_font_size(doc: pymupdf.Document) -> float:
    sizes: Counter[float] = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for span in line["spans"]:
                    sizes[round(span["size"], 1)] += len(span["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 10.0


# tables


@dataclass(slots=True)
class BuiltTable:
    header: list[str]  # output header: base header + "Section" when rows carry a group
    rows: list[list[str]]
    base_header: list[str]  # without "Section": what a continuation page is compared to
    caption: str = ""
    last_group: str = ""  # group label in force at the end, carried to a continuation


def _only_first_filled(row: list[str]) -> bool:
    return bool(row[0]) and not any(row[1:])


def _single_other_cell(row: list[str]) -> int | None:
    """Index of the only filled cell when it is not the first one (a wrapped cell)."""
    filled = [i for i, c in enumerate(row) if c]
    return filled[0] if len(filled) == 1 and filled[0] > 0 else None


def _looks_like_header(row: list[str]) -> bool:
    if len(row) > 1 and _only_first_filled(row):
        return False  # a title or group row, not column labels
    filled = [c for c in row if c]
    return len(filled) >= max(1, len(row) // 2) and not any(_is_numeric(c) for c in filled)


def _is_group_label(text: str) -> bool:
    """'Semestre 3', 'UE Fondamentale', 'السداسي الثالث' label the rows below them;
    a first-column cell starting in lowercase is the wrapped end of the previous one."""
    return not text[:1].islower()


def _build_table(
    raw: list[list[str | None]],
    prev_header: list[str] | None,
    at_page_top: bool,
    prev_group: str = "",
    prev_caption: str = "",
) -> BuiltTable | None:
    rows = [[_clean_cell(c) for c in r] for r in raw if r and any(c for c in r)]
    if not rows:
        return None
    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]

    # Title row ("Semestre 3" spanning the table, then the column labels) -> caption
    caption = ""
    if ncols > 1 and len(rows) > 1 and _only_first_filled(rows[0]) and _looks_like_header(rows[1]):
        caption = rows.pop(0)[0]

    group = ""
    if _looks_like_header(rows[0]):
        header, data = rows[0], rows[1:]
        # Two-row header (first row has merged cells, second row is also labels)
        if data and any(not c for c in header) and _looks_like_header(data[0]):
            top, sub = header, data[0]
            filled_top, last = [], ""
            for c in top:
                last = c or last
                filled_top.append(last)
            header = [
                f"{t} {s}".strip() if s and s != t else t
                for t, s in zip(filled_top, sub, strict=True)
            ]
            data = data[1:]
    elif prev_header is not None and len(prev_header) == ncols and at_page_top:
        # continuation of the table on the previous page: same columns, same group
        header, data = list(prev_header), rows
        group = prev_group
        caption = caption or prev_caption
    else:
        header, data = [f"Col{i + 1}" for i in range(ncols)], rows

    header = [h or f"Col{i + 1}" for i, h in enumerate(header)]

    # Group rows label the rows below them; wrapped cells are glued back to their row.
    kept: list[list[str]] = []
    groups: list[str] = []
    for row in data:
        if ncols > 1 and _only_first_filled(row):
            if _is_group_label(row[0]) or not kept:
                group = row[0]
            else:
                kept[-1][0] = f"{kept[-1][0]} {row[0]}"
            continue
        col = _single_other_cell(row) if ncols > 1 else None
        if col is not None and kept and not _is_numeric(row[col]):
            # e.g. a long course name wrapped onto a second line: NOT a group label
            kept[-1][col] = f"{kept[-1][col]} {row[col]}".strip()
            continue
        kept.append(row)
        groups.append(group)

    # Forward-fill merged cells, but only in leading non-numeric "grouping" columns
    # (e.g. Unité / UE); never invent numeric values.
    first_numeric = next((i for i in range(ncols) if any(_is_numeric(r[i]) for r in kept)), ncols)
    for i in range(1, len(kept)):
        for col in range(min(first_numeric, ncols - 1)):
            if not kept[i][col] and kept[i - 1][col]:
                kept[i][col] = kept[i - 1][col]

    if any(groups):
        out_header = [*header, "Section"]
        out_rows = [[*r, g] for r, g in zip(kept, groups, strict=True)]
    else:
        out_header, out_rows = header, kept
    return BuiltTable(out_header, out_rows, header, caption, group)


#  headings


def _looks_like_heading(text: str) -> bool:
    """Shape of a heading: short, not 'label : value', not ending with a number."""
    return len(text.split()) <= 8 and not _LABEL_VALUE.search(text) and not text[-1:].isdigit()


def _is_heading(text: str, size: float, bold: list[bool], body_size: float) -> bool:
    short = len(text) <= 120 and not text.endswith((".", ":", ";", ","))
    if not short:
        return False
    return (
        size >= body_size * 1.15
        or (bool(bold) and all(bold) and size >= body_size and _looks_like_heading(text))
        or bool(_HEADING_WORDS.match(text))
    )


#  main entry


def extract_pdf(file_path: Path, enable_ocr: bool = False) -> list[Block]:
    """Return the document as an ordered list of heading / text / table blocks."""
    blocks_out: list[Block] = []
    doc = pymupdf.open(file_path)
    try:
        boilerplate = _find_repeated_margins(doc)
        body_size = _body_font_size(doc)
        heading_sizes: list[float] = []
        prev_table: BuiltTable | None = None
        prev_table_page = 0

        with pdfplumber.open(file_path) as plumber:
            for page_num, (page, ppage) in enumerate(zip(doc, plumber.pages, strict=True), start=1):
                found = ppage.find_tables()
                table_boxes = [t.bbox for t in found]

                page_dict = page.get_text("dict")
                text_blocks = [b for b in page_dict["blocks"] if b.get("type") == 0]

                if enable_ocr and not text_blocks and page.get_images():
                    try:  # requires Tesseract installed
                        tp = page.get_textpage_ocr(full=True, language="fra+ara+eng")
                        page_dict = page.get_text("dict", textpage=tp)
                        text_blocks = [b for b in page_dict["blocks"] if b.get("type") == 0]
                    except Exception:  # noqa: BLE001 - OCR is optional
                        pass

                items: list[tuple[float, Block]] = []
                for b in _column_order(text_blocks, page.rect.width):
                    lines, sizes, bold = [], [], []
                    for line in b["lines"]:
                        # Mask per line: a PyMuPDF block can hold a caption AND table
                        # cells; table text is handled structurally below.
                        if _inside(line["bbox"], table_boxes):
                            continue
                        t = "".join(s["text"] for s in line["spans"]).strip()
                        if t and _boilerplate_key(t) not in boilerplate:
                            lines.append(t)
                            sizes += [s["size"] for s in line["spans"] if s["text"].strip()]
                            bold += [
                                bool(s["flags"] & 16) for s in line["spans"] if s["text"].strip()
                            ]
                    if not lines:
                        continue
                    text = normalize_text(" ".join(lines))
                    if not text:
                        continue
                    size = max(sizes) if sizes else body_size
                    if _is_heading(text, size, bold, body_size):
                        heading_sizes.append(round(size, 1))
                        items.append(
                            (
                                b["bbox"][1],
                                Block("heading", page_num, text, font_size=round(size, 1)),
                            )
                        )
                    else:
                        items.append((b["bbox"][1], Block("text", page_num, text)))

                for t in found:
                    # a continuation must follow a table of the previous (or same) page
                    prev = prev_table if page_num - prev_table_page <= 1 else None
                    built = _build_table(
                        t.extract(),
                        prev.base_header if prev else None,
                        at_page_top=t.bbox[1] < page.rect.height * 0.25,
                        prev_group=prev.last_group if prev else "",
                        prev_caption=prev.caption if prev else "",
                    )
                    if built is None:
                        continue
                    prev_table, prev_table_page = built, page_num
                    items.append(
                        (
                            t.bbox[1],
                            Block(
                                "table",
                                page_num,
                                header=built.header,
                                rows=built.rows,
                                caption=built.caption,
                            ),
                        )
                    )

                items.sort(key=lambda it: it[0])  # tables back in vertical position
                page_blocks = [blk for _, blk in items]
                # Short text line right above a table = caption (unless it has a title row)
                for i, blk in enumerate(page_blocks):
                    prev_blk = page_blocks[i - 1] if i > 0 else None
                    if (
                        blk.kind == "table"
                        and not blk.caption
                        and prev_blk
                        and prev_blk.kind != "table"
                        and len(prev_blk.text) <= 150
                    ):
                        blk.caption = prev_blk.text
                blocks_out.extend(page_blocks)
    finally:
        doc.close()

    # Rank heading sizes -> levels 1..n (largest font = level 1)
    ranks = {s: i + 1 for i, s in enumerate(sorted(set(heading_sizes), reverse=True))}
    for blk in blocks_out:
        if blk.kind == "heading":
            blk.level = min(ranks.get(blk.font_size, 3), 4)
    return blocks_out
