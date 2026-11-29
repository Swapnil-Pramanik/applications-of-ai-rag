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


# --- tables -----------------------------------------------------------------

SYLLABUS_ROWS = [
    ("Module", "Topics", "Lecture hours"),
    ("I", "Uninformed search, informed search", "12"),
    ("II", "Reasoning with uncertainty", "12"),
    ("III", "Hacks and heuristics", "6"),
]


def ruled_table_pdf(path: Path) -> Path:
    """A PDF with a heading, a ruled 3-column table, and a line after it."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Course: Applications of AI", fontsize=14)
    cols, y, h = [50, 110, 440, 540], 100, 24
    for row in SYLLABUS_ROWS:
        for c, value in enumerate(row):
            page.draw_rect(pymupdf.Rect(cols[c], y, cols[c + 1], y + h), color=(0, 0, 0))
            page.insert_text((cols[c] + 4, y + 16), value, fontsize=9)
        y += h
    page.insert_text((50, y + 30), "The project carries 30% of the marks.", fontsize=10)
    doc.save(path)
    return path


def test_table_rows_label_every_cell_with_its_column() -> None:
    text = parsers.table_rows([list(r) for r in SYLLABUS_ROWS[:2]])
    assert text == "Module: I; Topics: Uninformed search, informed search; Lecture hours: 12"
    assert parsers.table_rows([]) == ""
    assert parsers.table_rows([["Only", "header"]]) == "Only | header"
    # Empty cells are skipped and line breaks inside cells are flattened.
    assert parsers.table_rows([["A", "B"], ["x\ny", None]]) == "A: x y"
    assert parsers.table_rows([["A", "B"], ["1", "2"]], caption=" Semester:  II ") == (
        "Semester: II | A: 1; B: 2"
    )


def test_a_ruled_pdf_table_becomes_labelled_rows_in_reading_order(tmp_path: Path) -> None:
    path = ruled_table_pdf(tmp_path / "syllabus.pdf")
    text = parse_pdf(path, tables=True)[0].text
    lines = text.splitlines()

    # The heading just above the table becomes every row's caption.
    assert (
        "Course: Applications of AI | Module: III; Topics: Hacks and heuristics; Lecture hours: 6"
        in lines
    )
    # Heading before the table, the closing sentence after it, and no loose cells.
    assert lines[0] == "Course: Applications of AI"
    assert lines[-1] == "The project carries 30% of the marks."
    assert "Lecture hours" not in lines


def test_table_detection_is_off_by_default(tmp_path: Path) -> None:
    """The benchmark is parsed without it, so its measured numbers cannot move."""
    path = ruled_table_pdf(tmp_path / "syllabus.pdf")
    assert "Module: I;" not in parse_pdf(path)[0].text
    assert "Module: I;" in parse_document(path, tables=True)[0].text


def test_docx_tables_are_kept_in_order(tmp_path: Path) -> None:
    document = docx.Document()
    document.add_paragraph("Evaluation scheme")
    table = document.add_table(rows=3, cols=2)
    for r, row in enumerate([("Component", "Weightage"), ("Mid-term", "20%"), ("Project", "30%")]):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    document.add_paragraph("End of scheme")
    path = tmp_path / "scheme.docx"
    document.save(str(path))

    assert parse_docx(path)[0].text.splitlines() == [
        "Evaluation scheme",
        "Component: Mid-term; Weightage: 20%",
        "Component: Project; Weightage: 30%",
        "End of scheme",
    ]


# --- upload progress --------------------------------------------------------


def test_pdf_parsing_reports_each_page_read(tmp_path: Path) -> None:
    path = tmp_path / "three.pdf"
    doc = pymupdf.open()
    for n in range(3):
        doc.new_page().insert_text((72, 72), f"Page {n} has enough text to not be a scan.")
    doc.save(str(path))
    events: list[tuple[str, int, int]] = []
    parse_document(path, progress=lambda *e: events.append(e))
    assert events == [("reading", 1, 3), ("reading", 2, 3), ("reading", 3, 3)]


def test_non_pdf_parsing_reports_start_and_end() -> None:
    events: list[tuple[str, int, int]] = []
    parse_document(FIXTURES / "sample.txt", progress=lambda *e: events.append(e))
    assert events == [("reading", 0, 1), ("reading", 1, 1)]
