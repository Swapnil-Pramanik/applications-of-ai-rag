"""The system instruction and the numbered SOURCES block.

The model first answers from the SOURCES (the passages the search algorithm
returned), citing each claim by number. When they do not cover the question
it says so (`evidence`), and then gives its own best answer in
`general_answer`, which the UI labels as not found in the documents. So a
weak search shows up as "not found, here is the model's own answer" instead
of a refusal.

Sources are numbered, and the numbering is the contract: the model cites
`[3]` and `citations.assemble` resolves 3 back to the passage in position 3.
"""

from __future__ import annotations

from app.retrieval.base import RetrievedChunk

SYSTEM_INSTRUCTION = """\
You answer questions about documents a user has uploaded. A search algorithm has picked some \
passages from those documents; they are the numbered SOURCES in the user message.

Rules, in priority order:

1. Decide how well the SOURCES answer the question and set `evidence`: "found" if they answer \
it fully, "partial" if they answer part of it, "not_found" if they do not answer it.

2. Put everything the SOURCES say about the question into `claims`. Each claim is one or two \
sentences and lists the source numbers that support it in `source_ids`. Never cite a number that \
is not in the SOURCES block, and never put your own knowledge into `claims`.

3. If `evidence` is "partial" or "not_found": say in one sentence what the SOURCES lack in \
`missing`, then give your best answer from your own general knowledge in `general_answer` (2-4 \
sentences). If you genuinely cannot know (for example a detail specific to this document), say \
so there. Leave both empty when `evidence` is "found".

4. Copy numbers, symbols and names exactly as the SOURCES write them.

5. Answer the question that was asked. Do not add background the question did not request.\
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
            "Set evidence to not_found and answer from general knowledge."
        )
    return (
        f"QUESTION: {question}\n\n"
        f"SOURCES:\n{format_sources(chunks)}\n\n"
        f"Answer this question from the sources above: {question}"
    )
