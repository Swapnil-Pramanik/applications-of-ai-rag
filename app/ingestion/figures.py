"""Finds the figures (charts, graphs, diagrams) in an upload, as PNG images.

The text layer of a PDF says nothing about a chart: the bars and lines are
drawings or a picture, and at most the axis labels come through as loose words.
This module only *finds* figures and cuts them out; reading them is done by a
`FigureReader` (the vision model in `app/generation/vision.py`), which turns
each one into a passage that is indexed and cited like any other.

Where figures come from:
- **PDF, embedded pictures** (`page.get_image_info`): a chart exported as PNG.
- **PDF, vector drawings** (`page.cluster_drawings`): a chart drawn with lines
  and rectangles, as matplotlib or Excel export it. Clusters of only a few
  strokes (a frame, a rule) are not figures; neither are ruled tables, which
  `parsers.table_rows` already reads row by row (a "table" whose cells are mostly
  empty is a chart's gridlines, and is kept as a figure).
- **Word files**: every picture in the document package.
- **Images** (a photo or screenshot): the image itself.

Skipped: anything small (logos, icons, bullets) and anything covering most of a
page (a scanned page is OCR'd as text instead). The region is padded so axis
labels and the legend, which sit just outside the drawing, are in the picture
(words within `LABEL_REACH_PT` of it are taken in).
"""

from __future__ import annotations

import io
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pymupdf
from PIL import Image

# PyMuPDF ships no type hints; one untyped alias keeps the calls below type-checked.
Rect: Any = pymupdf.Rect

# Sizes in PDF points (1/72 inch). A chart narrower or shorter than this is a logo or icon.
MIN_WIDTH_PT = 110.0
MIN_HEIGHT_PT = 70.0
# A picture covering more of the page than this is a scan or a background, not a figure.
MAX_PAGE_SHARE = 0.85
# A vector cluster needs at least this many strokes to be a chart (a box is 1-4).
MIN_DRAWINGS = 8
# Words this close to a drawing (tick labels, axis titles, the legend) belong to it.
LABEL_REACH_PT = 40.0
PAD_PT = 6.0
RENDER_DPI = 150
# Word pictures smaller than this (pixels) are icons.
MIN_PIXELS = (150, 100)
# The vision model gains nothing from more pixels than this (longest side).
MAX_SIDE_PX = 1280
# A caption can sit below the legend, so look a little further than the label reach.
CAPTION_REACH_PT = 90.0
CAPTION_STARTS = ("fig", "figure", "chart", "graph", "plot", "diagram", "exhibit")


@dataclass(frozen=True)
class Figure:
    page_number: int  # 1-indexed; 1 for files without pages
    png: bytes
    caption: str = ""  # "Figure 2: ..." printed next to it, when there is one


class FigureReader(Protocol):
    def read(self, figure: Figure) -> str | None:
        """The figure as a passage of text, or None when it holds nothing worth indexing."""


Progress = Callable[[str, int, int], None]


def _to_png(image: Image.Image) -> bytes:
    image = image.convert("RGB")
    longest = max(image.size)
    if longest > MAX_SIDE_PX:
        scale = MAX_SIDE_PX / longest
        image = image.resize((round(image.width * scale), round(image.height * scale)))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def _overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    """How much of the smaller rectangle lies inside the other (0..1)."""
    inter = Rect(a) & b
    if inter.is_empty:
        return 0.0
    smaller = min(a.get_area(), b.get_area()) or 1.0
    return float(inter.get_area() / smaller)


def _inside(inner: pymupdf.Rect, outer: pymupdf.Rect, slack: float = 1.0) -> bool:
    """`inner` lies within `outer`. Works for lines too, whose boxes have no area."""
    return (
        inner.x0 >= outer.x0 - slack
        and inner.y0 >= outer.y0 - slack
        and inner.x1 <= outer.x1 + slack
        and inner.y1 <= outer.y1 + slack
    )


def _caption(page: Any, rect: pymupdf.Rect) -> str:
    """A "Figure 2: ..." line just below (or above) the figure, if the page has one."""
    best: tuple[float, str] | None = None
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        line = " ".join(str(text).split())
        if not line.lower().startswith(CAPTION_STARTS):
            continue
        if x1 < rect.x0 or x0 > rect.x1:
            continue
        # Below the figure (it may start just inside its box), or above it.
        gap = max(0.0, y0 - rect.y1) if y0 >= rect.y0 + rect.height / 2 else rect.y0 - y1
        if 0 <= gap <= CAPTION_REACH_PT and (best is None or gap < best[0]):
            best = (gap, line[:240])
    return best[1] if best else ""


def _big_enough(rect: pymupdf.Rect, page_area: float) -> bool:
    return (
        rect.width >= MIN_WIDTH_PT
        and rect.height >= MIN_HEIGHT_PT
        and rect.get_area() <= MAX_PAGE_SHARE * page_area
    )


def page_figure_rects(
    page: Any, table_rects: list[pymupdf.Rect] | None = None
) -> list[pymupdf.Rect]:
    """Regions of one PDF page that hold a figure, largest first, without duplicates."""
    page_area = page.rect.get_area()
    candidates: list[pymupdf.Rect] = []
    for info in page.get_image_info():
        rect = Rect(info["bbox"])
        if _big_enough(rect, page_area):
            candidates.append(rect)
    drawings = page.get_drawings()
    if len(drawings) >= MIN_DRAWINGS:
        for rect in page.cluster_drawings(drawings=drawings):
            rect = Rect(rect)
            if not _big_enough(rect, page_area):
                continue
            if any(_overlap(rect, t) > 0.5 for t in table_rects or []):
                continue  # a ruled table: already read as rows of text
            strokes = sum(1 for d in drawings if _inside(Rect(d["rect"]), rect))
            if strokes >= MIN_DRAWINGS:
                candidates.append(rect)
    kept: list[pymupdf.Rect] = []
    for rect in sorted(candidates, key=lambda r: -r.get_area()):
        if all(_overlap(rect, k) < 0.6 for k in kept):
            kept.append(rect)
    return kept


def _real_table(table: Any) -> bool:
    """A detected table whose cells mostly hold text. A chart's gridlines also look like a
    ruled table to `find_tables`, but nearly all of its "cells" are empty."""
    try:
        cells = [cell for row in table.extract() for cell in row]
    except Exception:  # noqa: BLE001
        return True
    filled = sum(1 for cell in cells if cell and str(cell).strip())
    return bool(cells) and filled / len(cells) >= 0.5


def _with_labels(page: Any, rect: pymupdf.Rect) -> pymupdf.Rect:
    """`rect` grown to take in the words around it: tick labels, axis titles, legend."""
    reach = rect + (-LABEL_REACH_PT, -LABEL_REACH_PT, LABEL_REACH_PT, LABEL_REACH_PT)
    grown: pymupdf.Rect = Rect(rect)
    for x0, y0, x1, y1, *_ in page.get_text("words"):
        word = Rect(x0, y0, x1, y1)
        if _inside(word, reach):
            grown |= word
    return grown


def pdf_figures(doc: Any, *, skip_pages: Collection[int] = (), limit: int) -> list[Figure]:
    """Figures in a PDF, in reading order, at most `limit`. `skip_pages` are 1-indexed."""
    figures: list[Figure] = []
    for number, page in enumerate(doc, start=1):
        if number in skip_pages:
            continue
        try:
            tables = [Rect(t.bbox) for t in page.find_tables().tables if _real_table(t)]
        except Exception:  # noqa: BLE001  # table detection is best effort here
            tables = []
        rects = sorted(page_figure_rects(page, tables), key=lambda r: (r.y0, r.x0))
        for rect in rects:
            clip = (_with_labels(page, rect) + (-PAD_PT, -PAD_PT, PAD_PT, PAD_PT)) & page.rect
            pix = page.get_pixmap(clip=clip, dpi=RENDER_DPI)
            image = Image.open(io.BytesIO(pix.tobytes("png")))
            figures.append(Figure(number, _to_png(image), _caption(page, rect)))
            if len(figures) >= limit:
                return figures
    return figures


def docx_figures(document: Any, *, limit: int) -> list[Figure]:
    """Pictures inside a Word document (page 1: Word files have no stored pages)."""
    figures: list[Figure] = []
    for part in document.part.related_parts.values():
        if not str(getattr(part, "content_type", "")).startswith("image/"):
            continue
        try:
            image = Image.open(io.BytesIO(part.blob))
            image.load()
        except Exception:  # noqa: BLE001  # EMF/WMF and other formats PIL cannot open
            continue
        if image.width < MIN_PIXELS[0] or image.height < MIN_PIXELS[1]:
            continue
        figures.append(Figure(1, _to_png(image)))
        if len(figures) >= limit:
            break
    return figures


def image_figure(path: Path) -> Figure:
    """A photo or screenshot: the whole image is the candidate figure."""
    with Image.open(path) as image:
        return Figure(1, _to_png(image))
