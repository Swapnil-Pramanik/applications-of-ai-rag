"""Generation tests — the trust boundary, not the SDK.

Nothing here touches the network. What is worth testing is every way the model
can hand back something we must not show as coming from the documents:
invented source numbers, uncited claims, "found" with no content, and
unparseable output. And that "not found" carries the model's own answer
instead of a refusal.
"""

from __future__ import annotations

import pytest

from app.generation.citations import assemble, resolve_source_ids
from app.generation.gemini import generate_answer
from app.generation.prompts import build_prompt, format_sources
from app.generation.schema import Answer, ModelAnswer, ModelClaim
from app.retrieval.base import RetrievedChunk


def chunk(vector_id: int, text: str, *, page: int = 1, source: str = "1706.03762.pdf"):
    return RetrievedChunk(
        vector_id=vector_id,
        text=text,
        page_number=page,
        chunk_index=vector_id,
        source_filename=source,
        score=1.0 / (vector_id + 1),
    )


CHUNKS = [
    chunk(0, "We used the Adam optimizer with beta_1 = 0.9, beta_2 = 0.98.", page=7),
    chunk(1, "The base model was trained for 100,000 steps.", page=7),
    chunk(2, "Adam's recommended default is beta_2 = 0.999.", page=2, source="1412.6980.pdf"),
]


class StubClient:
    def __init__(self, answer: ModelAnswer):
        self._answer = answer
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> ModelAnswer:
        self.prompts.append(prompt)
        return self._answer


# --- the numbered-source contract -----------------------------------------


def test_sources_are_numbered_from_one_and_carry_filename_and_page() -> None:
    block = format_sources(CHUNKS)
    assert block.startswith("[1] 1706.03762.pdf, page 7")
    assert "[3] 1412.6980.pdf, page 2" in block


def test_prompt_restates_the_question_after_the_sources() -> None:
    """Long prompts attend better at the ends; the sources block is the middle."""
    prompt = build_prompt("Which optimizer?", CHUNKS)
    assert prompt.index("Which optimizer?") < prompt.index("SOURCES:")
    assert prompt.rindex("Which optimizer?") > prompt.index("SOURCES:")


def test_no_retrieved_chunks_is_a_prompt_not_an_error() -> None:
    prompt = build_prompt("Anything?", [])
    assert "(none" in prompt


# --- resolution ------------------------------------------------------------


def test_source_ids_are_one_based() -> None:
    resolved, dropped = resolve_source_ids([1, 3], CHUNKS)
    assert [c.vector_id for c in resolved] == [0, 2]
    assert dropped == []


@pytest.mark.parametrize("bad_id", [0, 4, -1, 99])
def test_out_of_range_source_ids_are_dropped_and_counted(bad_id: int) -> None:
    """A model inventing source numbers must never reach a citation."""
    resolved, dropped = resolve_source_ids([1, bad_id], CHUNKS)
    assert [c.vector_id for c in resolved] == [0]
    assert dropped == [bad_id]


def test_duplicate_source_ids_cite_once() -> None:
    resolved, dropped = resolve_source_ids([2, 2, 2], CHUNKS)
    assert len(resolved) == 1 and dropped == []


# --- assembly: found, partial, not found ---------------------------------


def test_a_supported_answer_carries_citations_built_from_our_records() -> None:
    model_answer = ModelAnswer(
        evidence="found",
        claims=[ModelClaim(text="They used Adam with beta_2 = 0.98.", source_ids=[1])],
    )
    answer = assemble(model_answer, CHUNKS)

    assert answer.evidence == "found"
    citation = answer.claims[0].citations[0]
    # Page and filename come from ingestion, never from the model's text.
    assert (citation.source_filename, citation.page_number) == ("1706.03762.pdf", 7)
    assert citation.vector_id == 0


def test_not_found_is_passed_through_with_what_is_missing() -> None:
    answer = assemble(
        ModelAnswer(evidence="not_found", missing="No source gives the training cost."), CHUNKS
    )
    assert answer.evidence == "not_found"
    assert answer.claims == ()
    assert answer.missing == "No source gives the training cost."


def test_the_model_has_no_field_for_its_own_knowledge() -> None:
    """Answers come only from the sources: the schema cannot carry anything else."""
    assert set(ModelAnswer.model_fields) == {"evidence", "claims", "missing", "calculations"}


def test_the_prompt_forbids_outside_facts_but_allows_reasoning() -> None:
    from app.generation.prompts import SYSTEM_INSTRUCTION

    assert "Never bring in outside facts" in SYSTEM_INSTRUCTION
    assert "percentages" in SYSTEM_INSTRUCTION and "show" in SYSTEM_INSTRUCTION
    assert "column: value" in SYSTEM_INSTRUCTION


def test_the_conversation_is_context_never_a_source() -> None:
    from app.generation.schema import Exchange

    history = [Exchange("How many research credits?", "Research work totals 20 credits.")]
    prompt = build_prompt("So what percentage is that?", CHUNKS, history)
    assert prompt.index("CONVERSATION SO FAR (context only, not a source)") < prompt.index(
        "SOURCES:"
    )
    assert "Research work totals 20 credits." in prompt
    assert "CONVERSATION" not in build_prompt("q", CHUNKS)


def test_generate_answer_passes_the_history_to_the_model() -> None:
    from app.generation.schema import Exchange

    stub = StubClient(ModelAnswer(evidence="found", claims=[ModelClaim(text="A.", source_ids=[1])]))
    generate_answer("q", CHUNKS, client=stub, history=[Exchange("earlier", "answer")])
    assert "User: earlier" in stub.prompts[0]


def test_found_with_no_claims_becomes_not_found() -> None:
    answer = assemble(ModelAnswer(evidence="found", claims=[]), CHUNKS)
    assert answer.evidence == "not_found"
    assert answer.missing  # a default reason is filled in


def test_an_uncited_claim_is_removed_and_the_answer_downgraded_to_partial() -> None:
    """An uncited claim must never be shown as coming from the documents."""
    model_answer = ModelAnswer(
        evidence="found",
        claims=[
            ModelClaim(text="They used Adam.", source_ids=[1]),
            ModelClaim(text="It was trained on 8 GPUs.", source_ids=[9]),
        ],
    )
    answer = assemble(model_answer, CHUNKS, require_citation_per_claim=True)

    assert answer.evidence == "partial"
    assert [c.text for c in answer.claims] == ["They used Adam."]
    assert answer.dropped_source_ids == (9,)


def test_the_lenient_policy_keeps_the_claim_but_still_records_the_drop() -> None:
    model_answer = ModelAnswer(
        evidence="found",
        claims=[ModelClaim(text="It was trained on 8 GPUs.", source_ids=[9])],
    )
    answer = assemble(model_answer, CHUNKS, require_citation_per_claim=False)

    assert answer.evidence == "found"
    assert answer.claims[0].citations == ()
    assert answer.dropped_source_ids == (9,)


def test_citations_are_deduplicated_across_claims_in_first_use_order() -> None:
    model_answer = ModelAnswer(
        evidence="found",
        claims=[
            ModelClaim(text="Adam, beta_2 = 0.98.", source_ids=[1]),
            ModelClaim(text="Adam's default is 0.999.", source_ids=[3, 1]),
        ],
    )
    answer = assemble(model_answer, CHUNKS)
    assert [c.vector_id for c in answer.citations] == [0, 2]


def test_a_long_chunk_is_truncated_in_the_quote_but_not_in_the_record() -> None:
    long_chunk = chunk(0, "x" * 1000)
    answer = assemble(
        ModelAnswer(evidence="found", claims=[ModelClaim(text="A.", source_ids=[1])]),
        [long_chunk],
    )
    quote = answer.claims[0].citations[0].quote
    # A whole passage (600 chars by default) fits; only an unusually long one is cut.
    assert quote.endswith("…") and len(quote) <= 801


# --- end to end through a stub --------------------------------------------


def test_generate_answer_preserves_retrieval_order_into_the_numbering() -> None:
    """Source [1] must be the search's best passage; a reorder repoints every citation."""
    stub = StubClient(
        ModelAnswer(
            evidence="found",
            claims=[ModelClaim(text="beta_2 = 0.98.", source_ids=[1])],
        )
    )
    answer = generate_answer("Which optimizer?", CHUNKS, client=stub)

    assert answer.evidence == "found"
    assert answer.claims[0].citations[0].vector_id == CHUNKS[0].vector_id
    assert "[1] 1706.03762.pdf" in stub.prompts[0]


def test_answer_text_joins_claims() -> None:
    stub = StubClient(
        ModelAnswer(
            evidence="found",
            claims=[
                ModelClaim(text="They used Adam.", source_ids=[1]),
                ModelClaim(text="Beta_2 was 0.98.", source_ids=[1]),
            ],
        )
    )
    answer = generate_answer("q", CHUNKS, client=stub)
    assert answer.text == "They used Adam. Beta_2 was 0.98."


def test_empty_answer_has_no_text_and_no_citations() -> None:
    assert Answer(evidence="not_found").text == ""
    assert Answer(evidence="not_found").citations == ()


# --- the client wrapper, without the network ------------------------------


def test_unparseable_model_output_is_a_failed_call_not_an_answer() -> None:
    """`parsed` comes back None when the model is cut off by max_output_tokens."""

    class Truncated:
        parsed = None

    class FakeModels:
        def generate_content(self, **kwargs: object) -> Truncated:
            return Truncated()

    class FakeSDKClient:
        models = FakeModels()

    from app.generation.gemini import GeminiClient, GenerationUnavailableError

    with pytest.raises(GenerationUnavailableError, match="well-formed"):
        GeminiClient(client=FakeSDKClient()).generate("prompt")  # type: ignore[arg-type]


def test_building_a_client_without_an_api_key_fails_loudly_but_only_when_used() -> None:
    """Importing generation must not require credentials — same lesson as db/session."""
    from app.core import config
    from app.generation.gemini import GeminiClient

    original = config.settings.gemini_api_key
    config.settings.gemini_api_key = ""
    try:
        client = GeminiClient()  # constructing is fine
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            _ = client.client
    finally:
        config.settings.gemini_api_key = original


def test_an_upstream_failure_is_an_outage() -> None:
    """A 503 is reported as an outage, never shown as an answer."""
    from google.genai import errors

    from app.generation.gemini import GeminiClient, GenerationUnavailableError

    class Failing:
        def generate_content(self, **kwargs: object) -> None:
            raise errors.ServerError(
                503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}}
            )

    class FakeSDKClient:
        models = Failing()

    with pytest.raises(GenerationUnavailableError, match="503") as caught:
        GeminiClient(client=FakeSDKClient()).generate("prompt")  # type: ignore[arg-type]
    # 503 is worth retrying; 429 (quota spent) is not. Day 13 needs to tell them apart.
    assert caught.value.status_code == 503


def test_the_request_is_bounded_by_a_timeout_and_capped_retries() -> None:
    """An unbounded SDK retry turned one 503 into a 128s hang while measuring Day 10."""
    from app.core.config import settings
    from app.generation.gemini import GeminiClient

    options = GeminiClient(client=object())._http_options()  # type: ignore[arg-type]
    assert options.timeout == int(settings.gemini_timeout_seconds * 1000)
    assert options.retry_options is not None
    assert options.retry_options.attempts == settings.gemini_retry_attempts


def test_model_internal_citation_markers_are_stripped_from_claims() -> None:
    answer = assemble(
        ModelAnswer(
            evidence="found",
            claims=[ModelClaim(text="Total is 20【4†L5-L6】【6†L5-L6】.", source_ids=[1])],
        ),
        CHUNKS,
    )
    assert answer.claims[0].text == "Total is 20."


def test_the_calculator_fills_in_computed_numbers_in_claims() -> None:
    from app.generation.schema import ModelCalculation

    answer = assemble(
        ModelAnswer(
            evidence="found",
            claims=[ModelClaim(text="Total is {total} credits (source 4).", source_ids=[1, 2])],
            calculations=[ModelCalculation(name="total", expression="17+24+25+25+26+19+12+12")],
        ),
        CHUNKS,
    )
    assert answer.claims[0].text == "Total is 160 credits."
    assert [(c.name, c.shown) for c in answer.calculations] == [("total", "160")]


def test_the_prompt_forbids_totalling_an_incomplete_set() -> None:
    from app.generation.prompts import SYSTEM_INSTRUCTION

    assert "every member of that set" in SYSTEM_INSTRUCTION
    assert 'set `evidence` to "partial"' in SYSTEM_INSTRUCTION


def test_block_kinds_pass_through_so_the_ui_can_lay_out_lists_and_tables() -> None:
    model_answer = ModelAnswer(
        evidence="found",
        claims=[
            ModelClaim(kind="paragraph", text="Two semesters differ.", source_ids=[1]),
            ModelClaim(kind="bullet", text="**Semester I**: 17 credits", source_ids=[1]),
            ModelClaim(kind="table", text="| Sem | Cr |\n|---|---|\n| I | 17 |", source_ids=[2]),
        ],
    )
    answer = assemble(model_answer, CHUNKS)
    assert [c.kind for c in answer.claims] == ["paragraph", "bullet", "table"]
    assert answer.evidence == "found"


def test_a_heading_needs_no_source_and_does_not_downgrade_the_answer() -> None:
    model_answer = ModelAnswer(
        evidence="found",
        claims=[
            ModelClaim(kind="heading", text="## Credits", source_ids=[]),
            ModelClaim(kind="bullet", text="Semester I: 17", source_ids=[1]),
        ],
    )
    answer = assemble(model_answer, CHUNKS, require_citation_per_claim=True)
    assert answer.evidence == "found"
    assert answer.claims[0].kind == "heading" and answer.claims[0].text == "Credits"
    assert answer.claims[0].citations == ()
    # Headings state no fact, so they stay out of the plain-text answer.
    assert answer.text == "Semester I: 17"


def test_a_heading_left_with_nothing_under_it_is_removed() -> None:
    model_answer = ModelAnswer(
        evidence="found",
        claims=[
            ModelClaim(kind="heading", text="Credits", source_ids=[]),
            ModelClaim(kind="bullet", text="An uncited guess", source_ids=[]),
            ModelClaim(kind="heading", text="Research", source_ids=[]),
            ModelClaim(kind="paragraph", text="Research is 1 credit.", source_ids=[1]),
        ],
    )
    answer = assemble(model_answer, CHUNKS, require_citation_per_claim=True)
    assert [(c.kind, c.text) for c in answer.claims] == [
        ("heading", "Research"),
        ("paragraph", "Research is 1 credit."),
    ]
    assert answer.evidence == "partial"


def test_only_headings_is_not_an_answer() -> None:
    model_answer = ModelAnswer(
        evidence="found", claims=[ModelClaim(kind="heading", text="Credits", source_ids=[])]
    )
    assert assemble(model_answer, CHUNKS).evidence == "not_found"


def test_the_prompt_asks_for_chat_style_formatting() -> None:
    from app.generation.prompts import SYSTEM_INSTRUCTION

    for kind in ('"bullet"', '"numbered"', '"table"', '"heading"', "**bold**"):
        assert kind in SYSTEM_INSTRUCTION
