"""The shapes crossing the generation boundary — model output, and what we ship.

**Two different types on purpose.** `ModelAnswer` is what Gemini is asked to
produce and is *untrusted*: it is a language model's JSON, and the citation
fields in it are 1-based integers pointing into the numbered context block.
`Answer` is what leaves this package, and its citations are real
`RetrievedChunk` records the retriever actually returned.

**Why the model cites by index and never by filename or page.** Asking for
`"source": "1706.03762.pdf, p.7"` reads more natural and is unverifiable — the
model can emit a plausible filename and page for a chunk it never saw, and
nothing downstream can tell. An integer is checkable: it either indexes a chunk
we put in the prompt or it doesn't, and `citations.assemble` drops the ones that
don't. The citation is then constructed from *our* record of that chunk, so the
page number in the UI comes from PyMuPDF, not from the model.

This is the mechanism behind the Q5 promise that every claim maps to a source
doc + page + chunk ID that a reader can go verify.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from app.generation.calculator import Calculation
from app.retrieval.base import RetrievedChunk

BlockKind = Literal["paragraph", "heading", "bullet", "numbered", "table", "chart"]
ChartType = Literal["bar", "line", "pie"]


class ModelClaim(BaseModel):
    """One block of the answer: a cited claim, laid out the way a chat app would show it.

    `kind` lets an answer be more than a stack of paragraphs: consecutive
    `bullet`/`numbered` blocks become one list, a `table` holds a Markdown
    table, a `chart` holds a Markdown table the app draws as a chart (checked by
    `charts.py` first), and a `heading` titles the blocks under it. Every kind except
    `heading` is a factual claim and needs its own sources; a heading states
    no fact, so it needs none.
    """

    kind: BlockKind = Field(
        default="paragraph",
        description=(
            "paragraph: one or two sentences. bullet: one item of an unordered list. "
            "numbered: one step of an ordered list. table: a whole Markdown table (header row, "
            "separator row, data rows). chart: a Markdown table to draw as a chart (first "
            "column labels, other columns numbers). heading: a short section title (no "
            "sources needed)."
        ),
    )
    text: str = Field(
        description=(
            "The block's text. May use **bold**, *italic* and `code`. For a table, the Markdown "
            "table itself. No source numbers in the text."
        )
    )
    source_ids: list[int] = Field(
        default_factory=list,
        description="1-based numbers of the sources supporting this claim, from the SOURCES block.",
    )
    chart_type: ChartType = Field(
        default="bar",
        description="Only for kind chart: bar (categories), line (trend over time), pie (shares).",
    )


Evidence = Literal["found", "partial", "not_found"]


class ModelCalculation(BaseModel):
    """One computation the model asks the calculator to do (see `calculator.py`)."""

    name: str = Field(description="Short snake_case name, e.g. total_credits.")
    expression: str = Field(
        description="Arithmetic using numbers from the SOURCES and earlier names, e.g. 17+24+25."
    )


class ModelAnswer(BaseModel):
    """The structured output schema handed to the LLM.

    The model answers only from the numbered SOURCES (never from its own
    knowledge), says how well they cover the question (`evidence`), and cites
    each claim. `not_found` is what triggers the whole-document fallback in
    `ui/service.py`. `evidence` is a fixed set of values rather than free text
    so the service can rely on it.
    """

    evidence: Evidence = Field(
        description=(
            "found: the SOURCES fully answer the question. partial: they answer part of it. "
            "not_found: they do not answer it."
        )
    )
    claims: list[ModelClaim] = Field(
        default_factory=list,
        description="What the SOURCES say, as individually cited claims. Empty when not_found.",
    )
    missing: str = Field(
        default="",
        description="When evidence is partial or not_found: one sentence on what the SOURCES lack.",
    )
    calculations: list[ModelCalculation] = Field(
        default_factory=list,
        description="Every computed number, as a named expression; claims refer to it as {name}.",
    )


@dataclass(frozen=True)
class Exchange:
    """One earlier turn of the conversation: what the user asked and what we answered."""

    question: str
    answer: str


@dataclass(frozen=True)
class Citation:
    """A resolved pointer into the corpus. Every field comes from our records."""

    source_filename: str
    page_number: int
    chunk_index: int
    vector_id: int
    quote: str

    @classmethod
    def from_chunk(cls, chunk: RetrievedChunk, *, quote_chars: int = 800) -> Citation:
        quote = chunk.text.strip()
        if len(quote) > quote_chars:
            quote = quote[:quote_chars].rstrip() + "…"
        return cls(
            source_filename=chunk.source_filename,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            vector_id=chunk.vector_id,
            quote=quote,
        )


@dataclass(frozen=True)
class Claim:
    text: str
    citations: tuple[Citation, ...]
    kind: BlockKind = "paragraph"
    chart_type: ChartType | None = None  # set only for kind "chart"


@dataclass(frozen=True)
class Answer:
    """What the API returns: cited claims from the document, and what (if anything) is missing."""

    evidence: Evidence
    claims: tuple[Claim, ...] = ()
    missing: str = ""
    # The calculator's working, shown under the answer.
    calculations: tuple[Calculation, ...] = ()
    # Kept for observability rather than display: a nonzero count means the
    # model invented source numbers.
    dropped_source_ids: tuple[int, ...] = ()

    @property
    def text(self) -> str:
        """The factual blocks as plain text (headings left out), e.g. for conversation history."""
        return " ".join(claim.text for claim in self.claims if claim.kind != "heading")

    @property
    def citations(self) -> tuple[Citation, ...]:
        """Every citation across all claims, de-duplicated, in first-use order."""
        seen: dict[tuple[str, int, int], Citation] = {}
        for claim in self.claims:
            for citation in claim.citations:
                key = (citation.source_filename, citation.page_number, citation.chunk_index)
                seen.setdefault(key, citation)
        return tuple(seen.values())
