"""Reads charts, graphs and diagrams with a vision model, as citable passages.

`app/ingestion/figures.py` cuts the figures out of an upload; this module sends
each one to `qwen/qwen3.8-27b` on Groq (the only Groq model that takes images)
and turns its structured reading into a passage such as

    Figure on page 3 (line chart): Model accuracy and recall by epoch.
    X axis: Epoch. Y axis: Percent.
    Accuracy (%): Epoch 1 = 62; Epoch 2 = 71; Epoch 3 = 78
    Recall (%): Epoch 1 = ≈48; Epoch 2 = ≈55; Epoch 3 = ≈66
    ≈ = estimated from the chart's axis; the value is not printed in it.
    Summary: Both rise every epoch; accuracy stays above recall.

which is chunked, embedded and cited exactly like the document's text. So
"what was recall at epoch 3?" retrieves this passage and the answer cites the
figure's page.

**Honesty about estimates.** A value printed on the chart is copied; a value
read off the axis is marked `approximate` and shown with "≈" in the passage, so
neither the answer model nor the reader mistakes an estimate for a printed
number. Unreadable values are left out rather than guessed.

**Failure policy.** Photos, logos and decoration are skipped (no passage). If
the vision call fails (an outage, the rate limit, a malformed reply), the
figure's printed text is read with Tesseract instead, so an upload never fails
because of a figure, and what is indexed is still only what the image shows.
"""

from __future__ import annotations

import base64
import time
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.core.config import settings
from app.generation.groq import GROQ_URL
from app.ingestion import ocr as ocr_engine
from app.ingestion.figures import Figure

FigureKind = Literal["chart", "diagram", "table", "photo", "other"]


class Point(BaseModel):
    label: str = Field(description="The x-axis label, category or slice name, as printed.")
    value: float | None = Field(
        description="The value. null when it cannot be read; never guessed."
    )
    approximate: bool = Field(
        default=False,
        description="true when read off the axis or gridlines; false when printed in the chart.",
    )


class Series(BaseModel):
    name: str = Field(description="The series name from the legend ('' when there is one series).")
    points: list[Point] = Field(default_factory=list)


class FigureReading(BaseModel):
    """What the vision model is asked to return for one image."""

    kind: FigureKind = Field(
        description=(
            "chart: a bar, line, pie, scatter or area chart or graph. diagram: a flowchart, "
            "architecture or process diagram. table: a table drawn as an image. photo: a "
            "photograph. other: a logo, icon, decoration or anything else."
        )
    )
    chart_type: str = Field(default="", description="For a chart: bar, line, pie, scatter, area...")
    title: str = Field(default="", description="The title printed on the figure, if any.")
    x_axis: str = Field(default="", description="The x-axis title, with its unit.")
    y_axis: str = Field(default="", description="The y-axis title, with its unit.")
    series: list[Series] = Field(
        default_factory=list,
        description="Every data series with its points. For a table: one series per column.",
    )
    text: str = Field(
        default="",
        description="Other text printed in the figure (labels, notes, diagram boxes and arrows).",
    )
    summary: str = Field(
        default="",
        description="One or two sentences: what the figure shows (trend, largest, comparison).",
    )


VISION_INSTRUCTION = """\
You read one image from a document so its content can be searched. Describe ONLY what the image \
shows; never add outside knowledge.

- Classify it in `kind`. A photograph, logo, icon or decoration is "photo" or "other": then leave \
everything else empty except a short `summary`.
- For a chart or graph: give its type, title and axis titles (with units), then every series and \
every point in order. Copy each label exactly. If a value is printed in the chart (on a bar, a \
point, a slice), copy it and set `approximate` false. If it is not printed, read it off the axis \
and gridlines as carefully as you can and set `approximate` true. If you cannot read it, use null. \
For a pie chart, use the slice labels and their values or percentages. If the figure has several \
panels or sub-plots (for example one for recall and one for precision), give every series a name \
that says which panel it is in, such as "Fact recall - plain" and "Fact precision - plain", and \
put the panels in `title` ("Fact recall (left) and Fact precision (right)").
- For a table: one series per column, the row labels as the point labels.
- For a diagram: write the boxes, labels and how they connect in `text`.
- `summary`: one or two plain sentences on what it shows (the trend, the largest and smallest, \
the comparison).

Reply with one JSON object only, with exactly these keys, for example:
{"kind": "chart", "chart_type": "line", "title": "Sales by year", "x_axis": "Year", \
"y_axis": "Sales (USD m)", "series": [{"name": "North", "points": [{"label": "2021", \
"value": 40, "approximate": false}, {"label": "2022", "value": 55, "approximate": true}]}], \
"text": "", "summary": "Sales rose every year."}"""


class VisionUnavailableError(RuntimeError):
    pass


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def figure_passage(reading: FigureReading, figure: Figure) -> str | None:
    """The reading as a passage of text, or None for photos, logos and empty readings."""
    if reading.kind in ("photo", "other"):
        return None
    what = reading.chart_type.strip().lower() if reading.kind == "chart" else reading.kind
    if reading.kind == "chart" and what and "chart" not in what and "graph" not in what:
        what = f"{what} chart"
    head = f"Figure on page {figure.page_number} ({what or reading.kind})"
    lines = [f"{head}: {reading.title.strip()}" if reading.title.strip() else f"{head}."]
    if figure.caption:
        lines.append(f"Caption: {figure.caption}")
    axes = [
        f"X axis: {reading.x_axis.strip()}." if reading.x_axis.strip() else "",
        f"Y axis: {reading.y_axis.strip()}." if reading.y_axis.strip() else "",
    ]
    if any(axes):
        lines.append(" ".join(a for a in axes if a))
    estimated = False
    for series in reading.series:
        points = [p for p in series.points if p.value is not None and p.label.strip()]
        if not points:
            continue
        estimated = estimated or any(p.approximate for p in points)
        values = "; ".join(
            f"{p.label.strip()} = {'≈' if p.approximate else ''}{_number(p.value)}"  # type: ignore[arg-type]
            for p in points
        )
        lines.append(f"{series.name.strip()}: {values}" if series.name.strip() else values)
    if estimated:
        lines.append("≈ = estimated from the chart's axis; the value is not printed in it.")
    if reading.text.strip():
        lines.append(f"Text in the figure: {reading.text.strip()}")
    if reading.summary.strip():
        lines.append(f"Summary: {reading.summary.strip()}")
    return "\n".join(lines) if len(lines) > 1 else None


class GroqVisionClient:
    """One structured vision call per figure, on Groq's OpenAI-compatible API."""

    def __init__(
        self,
        http: httpx.Client | None = None,
        *,
        model: str | None = None,
        api_key: str | None = None,
        max_wait: float = 30.0,
        sleep: object = time.sleep,
    ):
        self._http = http
        self._model = model or settings.vision_model
        self._api_key = api_key if api_key is not None else settings.groq_api_key
        self._max_wait = max_wait
        self._sleep = sleep

    @property
    def http(self) -> httpx.Client:
        if self._http is None:
            if not self._api_key:
                raise VisionUnavailableError("GROQ_API_KEY (or GROQ_KEY) is not set")
            self._http = httpx.Client(
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=settings.vision_timeout_seconds,
            )
        return self._http

    def read(self, png: bytes) -> FigureReading:
        image = "data:image/png;base64," + base64.b64encode(png).decode()
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": VISION_INSTRUCTION},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read this image."},
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                },
            ],
            "temperature": 0.0,
            "max_completion_tokens": settings.vision_max_tokens,
            # Plain JSON mode with the shape shown in the prompt: with a strict schema
            # (constrained decoding) the model returned only the required fields and
            # skipped the data points; tested 2026-11-29.
            "response_format": {"type": "json_object"},
        }
        # The free tier allows ~4 figures a minute: wait out a short 429, at most twice.
        for attempt in range(3):
            try:
                response = self.http.post(GROQ_URL, json=body)
            except httpx.HTTPError as exc:
                raise VisionUnavailableError(f"vision request failed: {exc}") from exc
            if response.status_code == 429 and attempt < 2:
                try:
                    wait = float(response.headers.get("retry-after", "nan"))
                except ValueError:
                    wait = float("nan")
                if wait == wait and wait <= self._max_wait:  # not NaN, and short enough
                    self._sleep(wait + 0.5)  # type: ignore[operator]
                    continue
            if response.status_code != 200:
                raise VisionUnavailableError(
                    f"vision request failed ({response.status_code}): {response.text[:200]}"
                )
            break
        try:
            content = response.json()["choices"][0]["message"]["content"] or ""
            return FigureReading.model_validate_json(content)
        except (ValueError, KeyError, IndexError, TypeError, ValidationError) as exc:
            raise VisionUnavailableError("the vision model did not return a reading") from exc


def ocr_passage(figure: Figure) -> str | None:
    """Fallback: the text printed in the figure, read by Tesseract."""
    if not ocr_engine.tesseract_available():
        return None
    import io

    import numpy as np
    from PIL import Image

    gray = np.asarray(Image.open(io.BytesIO(figure.png)).convert("L"))
    text = " ".join(ocr_engine.read_text(gray).split())
    if len(text) < 20:
        return None
    caption = f" Caption: {figure.caption}." if figure.caption else ""
    return f"Figure on page {figure.page_number} (text printed in it, read by OCR).{caption} {text}"


class VisionFigureReader:
    """A `FigureReader`: the vision model first, Tesseract when it is unavailable."""

    def __init__(self, client: GroqVisionClient | None = None):
        self._client = client or GroqVisionClient()
        self.read_count = 0  # figures that produced a passage
        self.fallbacks = 0  # figures read by Tesseract because the vision call failed

    def read(self, figure: Figure) -> str | None:
        try:
            passage = figure_passage(self._client.read(figure.png), figure)
        except VisionUnavailableError:
            self.fallbacks += 1
            passage = ocr_passage(figure)
        if passage:
            self.read_count += 1
        return passage
