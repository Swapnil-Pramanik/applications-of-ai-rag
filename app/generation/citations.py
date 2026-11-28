"""Turns the model's claimed source numbers into citations we can stand behind.

This module is the trust boundary. Everything above it treats the LLM's output
as a suggestion; everything below it is grounded in passages the search
actually returned.

1. **Resolve.** A `source_id` of 3 becomes `chunks[2]`. Out-of-range and
   duplicate ids are dropped and counted.
2. **Enforce.** Under `require_citation_per_claim`, a claim with no valid
   citation is removed, and the answer is marked `partial` (if anything is
   left) or `not_found` (if nothing is), so the UI never shows an uncited claim
   as coming from the documents.
3. **Assemble.** Citations are built from our records of the passages, so
   filename, page and chunk index never come from the model's text.

Nothing from the model's own knowledge is ever passed through: the schema has
no field for it.
"""

from __future__ import annotations

import re

from app.core.config import settings
from app.generation.calculator import fill_in, run_all
from app.generation.schema import Answer, Citation, Claim, ModelAnswer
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
        resolved, dropped = resolve_source_ids(model_claim.source_ids, chunks)
        all_dropped.extend(dropped)
        if not resolved and strict:
            removed += 1
            continue
        claims.append(
            Claim(
                text=fill_in(clean_claim_text(model_claim.text), calculations),
                citations=tuple(Citation.from_chunk(chunk) for chunk in resolved),
            )
        )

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
