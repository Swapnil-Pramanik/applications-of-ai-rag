"""Format-specific parsers producing a common per-page text representation.

Every parser returns a list of `PageContent`, one entry per page, so that
downstream chunking can attach a page number to each chunk for citations.
Formats without a native page concept (TXT, MD) yield a single page; DOCX
has no reliable page boundary either (page breaks are a rendering artifact,
not stored per-run-of-text), so it is also treated as one page.

OCR (`app/ingestion/ocr.py`) is opt-in via `ocr=True`, which only uploads pass.
The benchmark corpus is parsed with OCR off, so a figure-only page in one of the
18 papers can never change the measured eval numbers. Images are always OCR'd:
they have no text layer to read.

**Tables.** Plain text extraction reads a table cell by cell, so "Module",
"Topics", "Lecture hours", "I", "Search ...", "12" come out as loose lines and
nothing ties 12 to Module I. With `tables=True` (uploads only, like OCR), ruled
PDF tables are found with PyMuPDF's `find_tables` and written one row per line
with the column names repeated: "Module: I; Topics: Search ...; Lecture hours: 12".
Every row then makes sense on its own, even when a chunk boundary splits the
table. DOCX tables (which the paragraph reader used to drop entirely) are
written the same way.

**Figures.** With a `figures` reader (uploads only), charts, graphs and diagrams
are found (`app/ingestion/figures.py`) and read by it (the vision model), and
each reading is added as an extra `PageContent` with the figure's page number,
right after that page, so it is chunked, searched and cited like the text.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import docx
import numpy as np
import pymupdf
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.config import settings
from app.ingestion import figures as figure_finder
from app.ingestion import ocr as ocr_engine
from app.ingestion.figures import Figure, FigureReader

# Upload progress: called as progress(stage, done, total). Stages used here:
# "reading" (text layer, per page), "ocr" (scanned pages, per page) and
# "figures" (charts and diagrams read by the vision model, per figure).
Progress = Callable[[str, int, int], None]


def _no_progress(stage: str, done: int, total: int) -> None:
    return None


@dataclass(frozen=True)
class PageContent:
    page_number: int  # 1-indexed
    text: str
    ocr: bool = False  # True when the text was read from an image, not a text layer
    figure: bool = False  # True when the text is a reading of a chart or diagram


# A PDF page with less text than this is treated as a scan and OCR'd (when OCR
# is on). Real text pages have hundreds of characters; scans have zero or a few
# stray glyphs from a scanner's stamp.
OCR_MIN_TEXT_CHARS = 20
# Render scanned pages at the resolution Tesseract is tuned for.
OCR_DPI = 300
# Tesseract takes ~1-3 s per page and uploads are synchronous, so a 200-page
# scan would hang the request. Refuse it with a clear message instead.
MAX_OCR_PAGES = 30


class UnsupportedFormatError(ValueError):
    pass


class OcrPageLimitError(ValueError):
    pass


def _render_page(page: pymupdf.Page) -> ocr_engine.Image:
    """Rasterise one PDF page as a grayscale image."""
    pix = page.get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csGRAY)
    # Rows can be padded past the image width (`stride`), so cut each row back.
    rows = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
    return np.ascontiguousarray(rows[:, : pix.width])


# A short line just above a table ("Semester: II") is taken as its caption.
CAPTION_MAX_CHARS = 80
CAPTION_MAX_GAP = 40  # points between the caption's bottom and the table's top


def table_rows(rows: list[list[str | None]], caption: str = "") -> str:
    """A table as one line per row, each cell labelled with its column name.

    With a `caption`, every row starts with it ("Semester: II | ..."), so a
    row still says which table it belongs to when chunking separates it from
    the heading.
    """
    clean = [[" ".join((cell or "").split()) for cell in row] for row in rows if row]
    if not clean:
        return ""
    header, body = clean[0], clean[1:]
    prefix = f"{' '.join(caption.split())} | " if caption.strip() else ""
    if not body:
        return prefix + " | ".join(header)
    lines = []
    for row in body:
        cells = [
            f"{name}: {value}" if name else value
            for name, value in zip(header, row, strict=False)
            if value
        ]
        if cells:
            lines.append(prefix + "; ".join(cells))
    return "\n".join(lines)


def _page_text_with_tables(page: Any) -> str:
    """Page text in reading order, with each ruled table replaced by labelled rows.

    `page` is a `pymupdf.Page`; typed as Any because pymupdf ships no types.
    """
    found = page.find_tables().tables
    if not found:
        text: str = page.get_text()
        return text
    boxes = [tuple(table.bbox) for table in found]

    def inside_a_table(x: float, y: float) -> bool:
        return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes)

    items: list[tuple[float, float, str]] = []
    blocks: list[tuple[float, str]] = []  # (bottom y, text) of text outside tables
    for x0, y0, x1, y1, block_text, _, block_type in page.get_text("blocks", sort=True):
        if block_type == 0 and not inside_a_table((x0 + x1) / 2, (y0 + y1) / 2):
            items.append((y0, x0, block_text.strip()))
            blocks.append((y1, " ".join(block_text.split())))
    for table, (x0, y0, _, _) in zip(found, boxes, strict=True):
        above = [
            (bottom, text)
            for bottom, text in blocks
            if bottom <= y0 + 3
            and y0 - bottom <= CAPTION_MAX_GAP
            and 0 < len(text) <= CAPTION_MAX_CHARS
        ]
        caption = max(above)[1] if above else ""
        items.append((y0, x0, table_rows(table.extract(), caption)))
    return "\n".join(text for _, _, text in sorted(items) if text)


def read_figures(
    pages: list[PageContent],
    figures: list[Figure],
    reader: FigureReader,
    progress: Progress = _no_progress,
) -> list[PageContent]:
    """`pages` with each figure's reading inserted right after its page."""
    readings: dict[int, list[PageContent]] = {}
    for done, figure in enumerate(figures):
        progress("figures", done, len(figures))
        text = reader.read(figure)
        if text:
            readings.setdefault(figure.page_number, []).append(
                PageContent(page_number=figure.page_number, text=text, figure=True)
            )
    if figures:
        progress("figures", len(figures), len(figures))
    merged: list[PageContent] = []
    for page in pages:
        merged.append(page)
        merged.extend(readings.pop(page.page_number, []))
    for rest in readings.values():  # a figure on a page with no text entry
        merged.extend(rest)
    return merged


def parse_pdf(
    path: Path,
    *,
    ocr: bool = False,
    tables: bool = False,
    progress: Progress = _no_progress,
    figures: FigureReader | None = None,
) -> list[PageContent]:
    pages = []
    with pymupdf.open(path) as doc:  # type: ignore[no-untyped-call]  # pymupdf untyped
        texts = []
        for number, page in enumerate(doc, start=1):
            texts.append(_page_text_with_tables(page) if tables else page.get_text())
            progress("reading", number, len(doc))
        scanned = [i for i, text in enumerate(texts) if len(text.strip()) < OCR_MIN_TEXT_CHARS]
        if ocr and len(scanned) > MAX_OCR_PAGES:
            raise OcrPageLimitError(
                f"{len(scanned)} pages have no text layer and need OCR; the limit is "
                f"{MAX_OCR_PAGES}. Split the scan or upload a PDF with selectable text."
            )
        read_by_ocr = 0
        for i, text in enumerate(texts):
            if ocr and i in scanned:
                progress("ocr", read_by_ocr, len(scanned))
                text = ocr_engine.read_text(_render_page(doc[i]))
                read_by_ocr += 1
                pages.append(PageContent(page_number=i + 1, text=text, ocr=True))
            else:
                pages.append(PageContent(page_number=i + 1, text=text))
        if figures is not None:
            found = figure_finder.pdf_figures(
                doc,
                skip_pages={i + 1 for i in scanned} if ocr else set(),
                limit=settings.max_figures_per_file,
            )
            pages = read_figures(pages, found, figures, progress)
    return pages


def parse_image(path: Path) -> list[PageContent]:
    """A photo or screenshot of a page: always OCR'd, one page."""
    text = ocr_engine.read_text(ocr_engine.load_image(str(path)))
    return [PageContent(page_number=1, text=text, ocr=True)]


def parse_docx(path: Path) -> list[PageContent]:
    """Paragraphs and tables, in document order (tables as labelled rows)."""
    document = docx.Document(str(path))
    parts: list[str] = []
    for element in document.element.body.iterchildren():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            parts.append(Paragraph(element, document).text)
        elif tag == "tbl":
            table = Table(element, document)
            parts.append(table_rows([[cell.text for cell in row.cells] for row in table.rows]))
    return [PageContent(page_number=1, text="\n".join(parts))]


def parse_text(path: Path) -> list[PageContent]:
    text = path.read_text(encoding="utf-8")
    return [PageContent(page_number=1, text=text)]


_PARSERS = {
    ".png": parse_image,
    ".jpg": parse_image,
    ".jpeg": parse_image,
    ".docx": parse_docx,
    ".txt": parse_text,
    ".md": parse_text,
}


def _file_figures(path: Path) -> list[Figure]:
    """Candidate figures in a non-PDF upload: Word pictures, or the image itself."""
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return figure_finder.docx_figures(
            docx.Document(str(path)), limit=settings.max_figures_per_file
        )
    if suffix in {".png", ".jpg", ".jpeg"}:
        return [figure_finder.image_figure(path)]
    return []


def parse_document(
    path: Path,
    *,
    ocr: bool = False,
    tables: bool = False,
    progress: Progress = _no_progress,
    figures: FigureReader | None = None,
) -> list[PageContent]:
    """Parse one file. `figures` (uploads only) reads charts and diagrams too."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, ocr=ocr, tables=tables, progress=progress, figures=figures)
    parser = _PARSERS.get(suffix)
    if parser is None:
        raise UnsupportedFormatError(
            f"no parser for {suffix!r} (supported: {sorted([*_PARSERS, '.pdf'])})"
        )
    progress("ocr" if parser is parse_image else "reading", 0, 1)
    pages = parser(path)
    progress("reading", 1, 1)
    if figures is not None:
        pages = read_figures(pages, _file_figures(path), figures, progress)
    return pages
