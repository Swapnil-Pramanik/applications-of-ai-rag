"""Turns the model's claimed source numbers into citations we can stand behind.

This module is the trust boundary. Everything above it treats the LLM's output
as a suggestion; everything below it is grounded in passages the search
actually returned.

1. **Resolve.** A `source_id` of 3 becomes `chunks[2]`. Out-of-range and
   duplicate ids are dropped and counted.
2. **Enforce.** Under `require_citation_per_claim`, a claim with no valid
   citation is removed (headings excepted: a section title states no fact, but
   one left with nothing under it is removed too), and the answer is marked
   `partial` (if anything is left) or `not_found` (if nothing is), so the UI
   never shows an uncited claim as coming from the documents.
3. **Check charts.** A `chart` claim is drawn only if its numbers all appear in
   the passages it cites or come from the calculator (`charts.py`); otherwise
   it is shown as a plain table. A block holding several tables is split into
   one block per table, and a table whose only sources are readings of a chart
   in the document is redrawn as that chart (same check).
4. **Assemble.** Citations are built from our records of the passages, so
   filename, page and chunk index never come from the model's text.

Nothing from the model's own knowledge is ever passed through: the schema has
no field for it.
"""

from __future__ import annotations

import re

from app.core.config import settings
from app.generation.calculator import fill_in, run_all
from app.generation.charts import (
    chart_data,
    figure_chart_type,
    is_grounded,
    parse_table,
    split_tables,
)
from app.generation.schema import Answer, BlockKind, ChartType, Citation, Claim, ModelAnswer
from app.retrieval.base import RetrievedChunk

# gpt-oss sometimes writes its own internal citation markers into the text,
# e.g. "...= 20【4†L5-L6】.", or "(source 10)". Our citations come from
# `source_ids`, so drop them.
_MODEL_MARKERS = re.compile(
    r"\s*【[^】]*】|\s*\((?:from )?sources? \d+(?:\s*(?:,|and|&)\s*\d+)*\)", re.IGNORECASE
)


def clean_claim_text(text: str) -> str:
    return _MODEL_MARKERS.sub("", text).strip()


def resolve_source_ids(
    source_ids: list[int], chunks: list[RetrievedChunk]
) -> tuple[list[RetrievedChunk], list[int]]:
    """Map 1-based ids to chunks. Returns (resolved, dropped) preserving order."""
    resolved: list[RetrievedChunk] = []
    dropped: list[int] = []
    seen: set[int] = set()
    for source_id in source_ids:
        if source_id in seen:
            continue
        seen.add(source_id)
        if 1 <= source_id <= len(chunks):
            resolved.append(chunks[source_id - 1])
        else:
            dropped.append(source_id)
    return resolved, dropped


def _drop_empty_headings(claims: list[Claim]) -> list[Claim]:
    """Remove headings with no factual block right after them."""
    return [
        claim
        for i, claim in enumerate(claims)
        if claim.kind != "heading" or (i + 1 < len(claims) and claims[i + 1].kind != "heading")
    ]


def chart_or_table(
    text: str, chart_type: ChartType, cited: list[RetrievedChunk], computed: list[float]
) -> tuple[BlockKind, ChartType | None]:
    """Draw it as a chart only when it is chart data and every number is in the sources."""
    data = chart_data(text)
    if data is not None and is_grounded(data, (c.text for c in cited), computed):
        return "chart", chart_type
    return ("table" if parse_table(text) else "paragraph"), None


def assemble(
    model_answer: ModelAnswer,
    chunks: list[RetrievedChunk],
    *,
    require_citation_per_claim: bool | None = None,
) -> Answer:
    """Validate and ground the model's answer."""
    strict = (
        settings.require_citation_per_claim
        if require_citation_per_claim is None
        else require_citation_per_claim
    )
    evidence = model_answer.evidence
    calculations = run_all([(c.name, c.expression) for c in model_answer.calculations])
    claims: list[Claim] = []
    all_dropped: list[int] = []
    removed = 0
    for model_claim in model_answer.claims:
        text = fill_in(clean_claim_text(model_claim.text), calculations)
        if model_claim.kind == "heading":
            if text:
                claims.append(Claim(text=text.strip("# ").strip(), citations=(), kind="heading"))
            continue
        resolved, dropped = resolve_source_ids(model_claim.source_ids, chunks)
        all_dropped.extend(dropped)
        if not resolved and strict:
            removed += 1
            continue
        if not text:
            continue
        citations = tuple(Citation.from_chunk(chunk) for chunk in resolved)
        if model_claim.kind not in ("table", "chart"):
            claims.append(Claim(text=text, citations=citations, kind=model_claim.kind))
            continue
        computed = [c.value for c in calculations if c.value is not None]
        # Data read from a chart in the document is drawn as that chart again.
        from_figure = figure_chart_type(chunk.text for chunk in resolved)
        for part in split_tables(text):
            kind: BlockKind = model_claim.kind
            chart_type: ChartType | None = None
            if kind == "chart" or from_figure:
                wanted = model_claim.chart_type if kind == "chart" else from_figure
                kind, chart_type = chart_or_table(part, wanted, resolved, computed)  # type: ignore[arg-type]
            claims.append(Claim(text=part, citations=citations, kind=kind, chart_type=chart_type))
    claims = _drop_empty_headings(claims)

    if not claims:
        evidence = "not_found"
    elif removed and evidence == "found":
        evidence = "partial"
    missing = model_answer.missing
    if evidence != "found" and not missing:
        missing = "The passages given to the model do not answer this."
    return Answer(
        evidence=evidence,
        claims=tuple(claims),
        missing=missing if evidence != "found" else "",
        calculations=tuple(calculations),
        dropped_source_ids=tuple(all_dropped),
    )
