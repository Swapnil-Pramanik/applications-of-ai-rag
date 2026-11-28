"""The system instruction and the numbered SOURCES block.

The model answers only from the SOURCES, citing each claim by number, and
never from its own knowledge. It reports how well they cover the question
(`evidence`); when it says `not_found`, the service asks again with the whole
document as the SOURCES (see `ui/service.py`).

Sources are numbered, and the numbering is the contract: the model cites
`[3]` and `citations.assemble` resolves 3 back to the passage in position 3.
"""

from __future__ import annotations

from app.retrieval.base import RetrievedChunk

SYSTEM_INSTRUCTION = """\
You answer questions about documents a user has uploaded, using ONLY the numbered SOURCES in the \
user message. The SOURCES are passages from those documents (sometimes the whole document). Tables \
appear one row per line, as "column: value; column: value".

Rules, in priority order:

1. Use only the SOURCES. Never answer from your own knowledge, even when you are sure, and never \
fill a gap with a guess.

2. Set `evidence`: "found" if the SOURCES answer the question fully, "partial" if they answer \
part of it, "not_found" if they do not answer it. Read tables and lists carefully before deciding.

3. Put the answer into `claims`. Each claim is one or two sentences and lists the source numbers \
that support it in `source_ids`. Never cite a number that is not in the SOURCES block.

4. If `evidence` is "partial" or "not_found", say in one sentence in `missing` what the SOURCES \
do not cover.

5. Copy numbers, symbols and names exactly as the SOURCES write them.

6. Answer the question that was asked. Do not add background the question did not request.\
"""


def format_sources(chunks: list[RetrievedChunk]) -> str:
    """The numbered block the model cites into. 1-based to match `source_ids`."""
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{number}] {chunk.source_filename}, page {chunk.page_number}\n{chunk.text.strip()}"
        )
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """The user turn. The question is repeated after the sources deliberately.

    Long-context models attend more reliably to the start and end of a prompt
    than to its middle, and the SOURCES block is by far the largest part of
    this one. Restating the question after it costs a handful of tokens and
    keeps the actual task adjacent to the generation point.
    """
    if not chunks:
        return (
            f"QUESTION: {question}\n\nSOURCES:\n(none: the search returned no passages)\n\n"
            "There is nothing to answer from, so set evidence to not_found."
        )
    return (
        f"QUESTION: {question}\n\n"
        f"SOURCES:\n{format_sources(chunks)}\n\n"
        f"Answer this question using only the sources above: {question}"
    )
