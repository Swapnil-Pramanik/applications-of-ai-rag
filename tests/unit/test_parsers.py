from pathlib import Path

import cv2
import docx
import pymupdf
import pytest

from app.ingestion import parsers
from app.ingestion.parsers import (
    OcrPageLimitError,
    UnsupportedFormatError,
    parse_document,
    parse_docx,
    parse_pdf,
    parse_text,
)
from tests.unit.test_ocr import needs_tesseract, text_page

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_parse_text_txt() -> None:
    pages = parse_text(FIXTURES / "sample.txt")
    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert "plain text fixture" in pages[0].text


def test_parse_text_md() -> None:
    pages = parse_text(FIXTURES / "sample.md")
    assert len(pages) == 1
    assert "# Sample Heading" in pages[0].text


def test_parse_docx(tmp_path: Path) -> None:
    doc_path = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_paragraph("First paragraph.")
    document.add_paragraph("Second paragraph.")
    document.save(str(doc_path))

    pages = parse_docx(doc_path)
    assert len(pages) == 1
    assert "First paragraph." in pages[0].text
    assert "Second paragraph." in pages[0].text


def test_parse_pdf_multi_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    for label in ("Page one text.", "Page two text."):
        page = doc.new_page()
        page.insert_text((72, 72), label)
    doc.save(str(pdf_path))
    doc.close()

    pages = parse_pdf(pdf_path)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "Page one text." in pages[0].text
    assert pages[1].page_number == 2
    assert "Page two text." in pages[1].text


def test_parse_document_dispatches_by_extension() -> None:
    pages = parse_document(FIXTURES / "sample.txt")
    assert "plain text fixture" in pages[0].text


def test_parse_document_unsupported_format(tmp_path: Path) -> None:
    bad_path = tmp_path / "sample.xyz"
    bad_path.write_text("nope")
    with pytest.raises(UnsupportedFormatError):
        parse_document(bad_path)


# --- OCR: scanned PDFs and photos ------------------------------------------------


def scanned_pdf(path: Path, pages: int = 1) -> Path:
    """A PDF whose pages are pictures of text, with no text layer (like a scan)."""
    ok, png = cv2.imencode(".png", text_page())
    assert ok
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page()
        page.insert_image(page.rect, stream=png.tobytes())
    doc.save(str(path))
    doc.close()
    return path


def test_scanned_pages_stay_empty_with_ocr_off(tmp_path: Path) -> None:
    """The benchmark corpus is parsed this way, so OCR can never move eval numbers."""
    pages = parse_document(scanned_pdf(tmp_path / "scan.pdf"))
    assert pages[0].text.strip() == "" and not pages[0].ocr


@needs_tesseract
def test_scanned_pages_are_read_with_ocr_on(tmp_path: Path) -> None:
    pages = parse_document(scanned_pdf(tmp_path / "scan.pdf"), ocr=True)
    assert pages[0].ocr and pages[0].page_number == 1
    assert "reranker" in pages[0].text.lower()


def test_text_pages_skip_ocr_even_with_ocr_on(tmp_path: Path) -> None:
    pdf_path = tmp_path / "text.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "A page with a real text layer, long enough.")
    doc.save(str(pdf_path))
    doc.close()
    pages = parse_pdf(pdf_path, ocr=True)
    assert not pages[0].ocr and "real text layer" in pages[0].text


def test_too_many_scanned_pages_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parsers, "MAX_OCR_PAGES", 1)
    path = scanned_pdf(tmp_path / "scan.pdf", pages=2)
    with pytest.raises(OcrPageLimitError, match="2 pages have no text layer"):
        parse_pdf(path, ocr=True)
    assert len(parse_pdf(path)) == 2  # OCR off: no limit, nothing is read


@needs_tesseract
@pytest.mark.parametrize("suffix", [".png", ".jpg", ".jpeg"])
def test_photos_are_always_ocrd(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"photo{suffix}"
    cv2.imwrite(str(path), text_page())
    pages = parse_document(path)
    assert len(pages) == 1 and pages[0].ocr
    assert "retrieval" in pages[0].text.lower()
