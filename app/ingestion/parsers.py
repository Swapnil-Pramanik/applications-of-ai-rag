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
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import docx
import numpy as np
import pymupdf

from app.ingestion import ocr as ocr_engine


@dataclass(frozen=True)
class PageContent:
    page_number: int  # 1-indexed
    text: str
    ocr: bool = False  # True when the text was read from an image, not a text layer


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


def parse_pdf(path: Path, *, ocr: bool = False) -> list[PageContent]:
    pages = []
    with pymupdf.open(path) as doc:  # type: ignore[no-untyped-call]  # pymupdf untyped
        texts = [page.get_text() for page in doc]
        scanned = [i for i, text in enumerate(texts) if len(text.strip()) < OCR_MIN_TEXT_CHARS]
        if ocr and len(scanned) > MAX_OCR_PAGES:
            raise OcrPageLimitError(
                f"{len(scanned)} pages have no text layer and need OCR; the limit is "
                f"{MAX_OCR_PAGES}. Split the scan or upload a PDF with selectable text."
            )
        for i, text in enumerate(texts):
            if ocr and i in scanned:
                text = ocr_engine.read_text(_render_page(doc[i]))
                pages.append(PageContent(page_number=i + 1, text=text, ocr=True))
            else:
                pages.append(PageContent(page_number=i + 1, text=text))
    return pages


def parse_image(path: Path) -> list[PageContent]:
    """A photo or screenshot of a page: always OCR'd, one page."""
    text = ocr_engine.read_text(ocr_engine.load_image(str(path)))
    return [PageContent(page_number=1, text=text, ocr=True)]


def parse_docx(path: Path) -> list[PageContent]:
    document = docx.Document(str(path))
    text = "\n".join(p.text for p in document.paragraphs)
    return [PageContent(page_number=1, text=text)]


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


def parse_document(path: Path, *, ocr: bool = False) -> list[PageContent]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, ocr=ocr)
    parser = _PARSERS.get(suffix)
    if parser is None:
        raise UnsupportedFormatError(
            f"no parser for {suffix!r} (supported: {sorted([*_PARSERS, '.pdf'])})"
        )
    return parser(path)
