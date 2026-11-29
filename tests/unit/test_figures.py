"""Figures: finding charts in uploads, reading them with the vision model (mocked), and
indexing the reading as a passage. No network."""

from __future__ import annotations

import io
import json
from pathlib import Path

import docx
import httpx
import pymupdf
import pytest
from PIL import Image, ImageDraw

from app.generation.vision import (
    FigureReading,
    GroqVisionClient,
    VisionFigureReader,
    VisionUnavailableError,
    figure_passage,
)
from app.ingestion import figures as F
from app.ingestion.figures import Figure
from app.ingestion.parsers import parse_document

READING = {
    "kind": "chart",
    "chart_type": "bar",
    "title": "Students enrolled per year",
    "x_axis": "Year",
    "y_axis": "Students",
    "series": [
        {
            "name": "Students",
            "points": [
                {"label": "2020", "value": 120, "approximate": False},
                {"label": "2021", "value": 145, "approximate": True},
                {"label": "2022", "value": None, "approximate": False},
            ],
        }
    ],
    "text": "",
    "summary": "Enrolment rose every year.",
}


def chart_png(size: tuple[int, int] = (420, 300)) -> bytes:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for i, v in enumerate([40, 65, 90]):
        draw.rectangle([60 + i * 110, 260 - 2 * v, 120 + i * 110, 260], fill="black")
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def vector_chart_pdf(path: Path) -> Path:
    """A page with text, a vector bar chart (with gridlines), a ruled table and a logo."""
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()
    page.insert_text((72, 60), "Enrolment grew over the period.", fontsize=11)
    page.draw_rect(pymupdf.Rect(500, 30, 530, 50), fill=(0, 0, 0))  # type: ignore[no-untyped-call]  # logo
    x0, y0, w, h = 100, 120, 380, 220
    for i in range(5):
        y = y0 + h - i * h / 4
        page.draw_line((x0, y), (x0 + w, y), color=(0.85, 0.85, 0.85))
        page.insert_text((x0 - 28, y + 3), str(i * 50), fontsize=8)
    page.draw_line((x0, y0), (x0, y0 + h))
    page.draw_line((x0, y0 + h), (x0 + w, y0 + h))
    for i, v in enumerate([120, 145, 180, 210]):
        bx = x0 + 30 + i * 90
        page.draw_rect(
            pymupdf.Rect(bx, y0 + h - v / 200 * h, bx + 50, y0 + h), fill=(0.2, 0.2, 0.2)
        )  # type: ignore[no-untyped-call]
        page.insert_text((bx + 12, y0 + h + 14), str(2020 + i), fontsize=9)
    page.insert_text((x0, y0 + h + 40), "Figure 1: Enrolment, 2020-2023.", fontsize=9)
    rows = [("Module", "Hours"), ("I", "12"), ("II", "10"), ("III", "14")]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(72 + c * 120, 420 + r * 22, 192 + c * 120, 442 + r * 22)  # type: ignore[no-untyped-call]
            page.draw_rect(rect)
            page.insert_text((rect.x0 + 5, rect.y0 + 15), cell, fontsize=9)
    doc.save(path)
    return path


class FakeReader:
    def __init__(self, text: str | None = "Figure reading") -> None:
        self.text = text
        self.seen: list[Figure] = []

    def read(self, figure: Figure) -> str | None:
        self.seen.append(figure)
        return self.text


# --- finding figures ----------------------------------------------------------------


def test_a_vector_chart_is_found_but_not_a_logo_or_a_ruled_table(tmp_path: Path) -> None:
    pdf = vector_chart_pdf(tmp_path / "report.pdf")
    with pymupdf.open(pdf) as doc:  # type: ignore[no-untyped-call]
        figures = F.pdf_figures(doc, limit=10)
    assert len(figures) == 1
    assert figures[0].page_number == 1
    assert figures[0].caption == "Figure 1: Enrolment, 2020-2023."
    image = Image.open(io.BytesIO(figures[0].png))
    assert image.width > 300  # rendered region, with the axis labels around it


def test_an_embedded_chart_picture_is_found(tmp_path: Path) -> None:
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(72, 100, 492, 400), stream=chart_png())  # type: ignore[no-untyped-call]
    page.insert_image(pymupdf.Rect(500, 20, 530, 40), stream=chart_png((60, 40)))  # type: ignore[no-untyped-call]  # icon
    path = tmp_path / "pic.pdf"
    doc.save(path)
    with pymupdf.open(path) as opened:  # type: ignore[no-untyped-call]
        figures = F.pdf_figures(opened, limit=10)
    assert len(figures) == 1


def test_figures_stop_at_the_limit_and_skip_scanned_pages(tmp_path: Path) -> None:
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    for _ in range(3):
        doc.new_page().insert_image(pymupdf.Rect(72, 100, 492, 400), stream=chart_png())  # type: ignore[no-untyped-call]
    path = tmp_path / "many.pdf"
    doc.save(path)
    with pymupdf.open(path) as opened:  # type: ignore[no-untyped-call]
        assert len(F.pdf_figures(opened, limit=2)) == 2
        assert [f.page_number for f in F.pdf_figures(opened, skip_pages={1, 2}, limit=9)] == [3]


def test_word_pictures_are_figures_but_icons_are_not(tmp_path: Path) -> None:
    document = docx.Document()
    document.add_paragraph("Results below.")
    document.add_picture(io.BytesIO(chart_png()))
    document.add_picture(io.BytesIO(chart_png((40, 40))))
    path = tmp_path / "report.docx"
    document.save(str(path))
    figures = F.docx_figures(docx.Document(str(path)), limit=10)
    assert len(figures) == 1


def test_a_caption_that_starts_inside_the_figure_box_is_found(tmp_path: Path) -> None:
    """Papers often place "Fig. 1." so close that its block overlaps the plot's box."""
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(72, 100, 492, 400), stream=chart_png())  # type: ignore[no-untyped-call]
    page.insert_text((72, 398), "Fig. 1. Fact recall against mixing level.", fontsize=9)
    path = tmp_path / "paper.pdf"
    doc.save(path)
    with pymupdf.open(path) as opened:  # type: ignore[no-untyped-call]
        assert (
            F.pdf_figures(opened, limit=5)[0].caption == "Fig. 1. Fact recall against mixing level."
        )


def test_large_images_are_shrunk_before_they_are_sent() -> None:
    image = Image.open(io.BytesIO(F._to_png(Image.new("RGB", (4000, 1000), "white"))))
    assert max(image.size) == F.MAX_SIDE_PX


# --- parsing with a reader ------------------------------------------------------------


def test_each_reading_becomes_a_passage_right_after_its_page(tmp_path: Path) -> None:
    pdf = vector_chart_pdf(tmp_path / "report.pdf")
    reader = FakeReader("Figure on page 1 (bar chart): Students per year")
    pages = parse_document(pdf, figures=reader)
    assert [(p.page_number, p.figure) for p in pages] == [(1, False), (1, True)]
    assert pages[1].text.startswith("Figure on page 1")
    assert reader.seen[0].caption.startswith("Figure 1")


def test_no_reader_means_no_figure_passages(tmp_path: Path) -> None:
    pages = parse_document(vector_chart_pdf(tmp_path / "report.pdf"))
    assert not any(p.figure for p in pages)


def test_a_figure_with_nothing_to_index_adds_no_passage(tmp_path: Path) -> None:
    pages = parse_document(vector_chart_pdf(tmp_path / "report.pdf"), figures=FakeReader(None))
    assert not any(p.figure for p in pages)


def test_figure_reading_reports_progress(tmp_path: Path) -> None:
    seen: list[tuple[str, int, int]] = []
    parse_document(
        vector_chart_pdf(tmp_path / "report.pdf"),
        figures=FakeReader(),
        progress=lambda stage, done, total: seen.append((stage, done, total)),
    )
    assert [s for s in seen if s[0] == "figures"] == [("figures", 0, 1), ("figures", 1, 1)]


# --- the reading as a passage -----------------------------------------------------------


def test_a_reading_becomes_a_passage_that_marks_estimates_and_drops_unreadable_values() -> None:
    passage = figure_passage(
        FigureReading.model_validate(READING), Figure(3, b"", "Figure 2: Enrolment")
    )
    assert passage is not None
    assert passage.startswith("Figure on page 3 (bar chart): Students enrolled per year")
    assert "Caption: Figure 2: Enrolment" in passage
    assert "Students: 2020 = 120; 2021 = ≈145" in passage
    assert "2022" not in passage  # null: not readable, so not guessed
    assert "≈ = estimated" in passage
    assert "Summary: Enrolment rose every year." in passage


def test_photos_and_logos_are_not_indexed() -> None:
    for kind in ("photo", "other"):
        reading = FigureReading(kind=kind, summary="A campus building.")  # type: ignore[arg-type]
        assert figure_passage(reading, Figure(1, b"")) is None


# --- the vision client (mock HTTP) ---------------------------------------------------------


def vision_client(
    *responses: httpx.Response,
) -> tuple[GroqVisionClient, list[dict[str, object]], list[float]]:
    sent: list[dict[str, object]] = []
    waits: list[float] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return queue.pop(0)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return GroqVisionClient(http, api_key="test", sleep=waits.append), sent, waits


def ok(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_the_image_is_sent_to_the_vision_model_and_the_reading_parsed() -> None:
    client, sent, _ = vision_client(ok(json.dumps(READING)))
    reading = client.read(chart_png())
    assert reading.kind == "chart"
    assert reading.series[0].points[1].approximate is True
    body = sent[0]
    assert body["model"] == "qwen/qwen3.8-27b"
    content = body["messages"][1]["content"]  # type: ignore[index]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")  # type: ignore[index]


def test_a_short_rate_limit_is_waited_out() -> None:
    client, sent, waits = vision_client(
        httpx.Response(429, headers={"retry-after": "4"}, text="rate limit"),
        ok(json.dumps(READING)),
    )
    assert client.read(chart_png()).title == "Students enrolled per year"
    assert len(sent) == 2
    assert waits == [4.5]


def test_a_long_rate_limit_or_bad_reply_is_a_failed_reading() -> None:
    client, _, waits = vision_client(
        httpx.Response(429, headers={"retry-after": "600"}, text="daily")
    )
    with pytest.raises(VisionUnavailableError):
        client.read(chart_png())
    assert waits == []
    client, _, _ = vision_client(ok("not json"))
    with pytest.raises(VisionUnavailableError):
        client.read(chart_png())


def test_the_reader_falls_back_to_ocr_when_the_vision_model_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, _ = vision_client(httpx.Response(503, text="busy"))
    monkeypatch.setattr(
        "app.generation.vision.ocr_passage", lambda f: "Figure on page 1 (text printed in it)."
    )
    reader = VisionFigureReader(client)
    assert reader.read(Figure(1, chart_png())) == "Figure on page 1 (text printed in it)."
    assert (reader.fallbacks, reader.read_count) == (1, 1)
