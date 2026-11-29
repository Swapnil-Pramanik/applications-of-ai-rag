"""The notebook's decision logic (retrieve, answer, whole-document fallback), without models.

The keyword (BM25) strategy needs no model; the others get a constant-vector
embedder stub and a fixed-score reranker. The LLM is a stub that returns a
scripted sequence of answers, so the fallback path can be driven step by step.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.core.config import settings
from app.generation.gemini import GenerationUnavailableError
from app.generation.planner import QueryPlan
from app.generation.schema import Answer, Citation, Claim, Exchange, ModelAnswer, ModelClaim
from app.ingestion.embedder import Embedder
from app.ingestion.pipeline import EmbeddedChunk
from app.retrieval.base import RetrievedChunk
from app.retrieval.reranker import Reranker
from eval.harness.corpus_index import STRATEGIES as EVAL_STRATEGIES
from eval.harness.corpus_index import EvalCorpus
from ui.service import (
    STRATEGIES,
    DemoService,
    NoSourcesError,
    UploadError,
    numbered_claims,
)

TEXTS = [
    ("1412.6980.pdf", "adam default settings are alpha 0.001 beta1 0.9 beta2 0.999"),
    ("1706.03762.pdf", "we used the adam optimizer with beta2 0.98"),
    ("1512.03385.pdf", "residual learning eases the training of deep networks"),
]


def make_corpus() -> EvalCorpus:
    chunks = [
        EmbeddedChunk(vector_id=i, chunk_index=i, page_number=i + 1, text=t, source_filename=f)
        for i, (f, t) in enumerate(TEXTS)
    ]
    vectors = np.ones((len(chunks), settings.embedding_dim), dtype="float32")
    return EvalCorpus(chunks, vectors, 600, 90)


FOUND = ModelAnswer(evidence="found", claims=[ModelClaim(text="Beta2 is 0.999.", source_ids=[1])])
NOT_FOUND = ModelAnswer(evidence="not_found", missing="The passages do not say.")
PARTIAL = ModelAnswer(
    evidence="partial",
    claims=[ModelClaim(text="Adam is used.", source_ids=[1])],
    missing="The value is not given.",
)


class StubClient:
    """Returns the scripted answers in order (the last one repeats), or raises."""

    def __init__(
        self,
        *answers: ModelAnswer,
        error: Exception | None = None,
        fail_on_call: int | None = None,
        fail_on_calls: tuple[int, ...] = (),
    ):
        self._answers = list(answers) or [FOUND]
        self._error = error
        self._fail_on = set(fail_on_calls) | ({fail_on_call} if fail_on_call else set())
        self.calls = 0
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> ModelAnswer:
        self.calls += 1
        self.prompts.append(prompt)
        if self._error is not None and (not self._fail_on or self.calls in self._fail_on):
            raise self._error
        return self._answers[min(self.calls, len(self._answers)) - 1]


class OnesModel:
    """Embedding stub: every text maps to the same unit-ish vector."""

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.ones((len(texts), settings.embedding_dim), dtype=np.float32)


def ones_embedder() -> Embedder:
    return Embedder(model=OnesModel())  # type: ignore[arg-type]


class FixedReranker(Reranker):
    """Every passage gets the same cross-encoder score."""

    def __init__(self, score: float = 5.0):
        super().__init__(model=object())
        self._score = score

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [self._score] * len(texts)


def service(client: StubClient | None = None, top_k: int = 1, **kwargs: object) -> DemoService:
    return DemoService(
        make_corpus(),
        client=client or StubClient(),
        embedder=ones_embedder(),
        reranker=FixedReranker(),
        top_k=top_k,
        **kwargs,  # type: ignore[arg-type]
    )


QUESTION = "adam beta2 default"


# --- the strategies --------------------------------------------------------


def test_three_strategies_one_per_category_all_measured_by_the_eval() -> None:
    assert [s.family for s in STRATEGIES] == ["uninformed", "informed", "reranked"]
    assert {s.key for s in STRATEGIES} <= set(EVAL_STRATEGIES)


@pytest.mark.parametrize("strategy", [s.key for s in STRATEGIES])
def test_every_strategy_retrieves_and_answers(strategy: str) -> None:
    result = service().ask(QUESTION, strategy)
    assert result.status == "found" and result.answered_from == "passages"
    assert len(result.retrieved) == 1
    assert result.retrieval_seconds >= 0 and result.answer_seconds >= 0


def test_an_unknown_strategy_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown strategy"):
        service().ask(QUESTION, "bfs")


def test_retrievers_are_built_once_per_strategy_and_selection() -> None:
    svc = service()
    assert svc.retriever("sparse") is svc.retriever("sparse")
    assert svc.retriever("sparse", ["1412.6980.pdf"]) is not svc.retriever("sparse")


# --- answering and the whole-document fallback ------------------------------


def test_a_found_answer_makes_one_llm_call() -> None:
    client = StubClient(FOUND)
    result = service(client).ask(QUESTION, "sparse")

    assert result.status == "found" and result.fallback is None
    assert client.calls == 1
    assert result.retrieved[0].source_filename == "1412.6980.pdf"


def test_when_the_passages_miss_the_whole_document_is_read() -> None:
    client = StubClient(NOT_FOUND, FOUND)
    result = service(client).ask(QUESTION, "sparse")

    assert client.calls == 2
    assert result.status == "found" and result.answered_from == "document"
    assert result.fallback is not None and result.fallback.used
    assert result.fallback.first_status == "not_found"
    assert (result.fallback.passages_read, result.fallback.total_passages) == (3, 3)
    # The second prompt carries every passage of the document.
    assert all(text in client.prompts[1] for _, text in TEXTS)


def test_not_in_the_document_even_after_reading_it_all() -> None:
    client = StubClient(NOT_FOUND, NOT_FOUND)
    result = service(client).ask(QUESTION, "sparse")

    assert result.status == "not_found"
    assert result.answer is not None and result.answer.missing


def test_a_partial_first_answer_is_kept_when_the_document_does_no_better() -> None:
    client = StubClient(PARTIAL, NOT_FOUND)
    result = service(client).ask(QUESTION, "sparse")

    assert result.status == "partial" and result.answered_from == "passages"
    assert result.fallback is not None and not result.fallback.used


def test_no_second_call_when_the_passages_already_are_the_whole_document() -> None:
    client = StubClient(NOT_FOUND)
    # Dense search returns every passage when k exceeds the document (BM25 skips zero scores).
    result = service(client, top_k=5).ask(QUESTION, "dense")

    assert client.calls == 1 and result.fallback is None
    assert result.status == "not_found"


def test_a_long_document_is_cut_to_its_best_passages_in_reading_order() -> None:
    svc = service(fallback_max_chars=110)  # room for two of the three passages
    passages, total = svc.document_passages(QUESTION)

    assert total == 3 and len(passages) == 2
    assert [p.vector_id for p in passages] == sorted(p.vector_id for p in passages)
    assert sum(len(p.text) for p in passages) <= 110


def test_a_failed_fallback_keeps_the_first_answer_and_says_why() -> None:
    client = StubClient(
        PARTIAL, error=GenerationUnavailableError("quota", status_code=429), fail_on_call=2
    )
    result = service(client).ask(QUESTION, "sparse")

    assert result.status == "partial"
    assert result.fallback is not None and result.fallback.error is not None
    assert "rate limit" in result.fallback.error
    assert result.answered_from == "passages"


def test_an_llm_outage_is_an_error_and_keeps_retrieval() -> None:
    client = StubClient(error=GenerationUnavailableError("quota", status_code=429))
    result = service(client).ask(QUESTION, "sparse")

    assert result.status == "error"
    assert result.error is not None and "rate limit" in result.error
    assert result.retrieved


def test_retrieval_only_mode_spends_no_llm_call() -> None:
    client = StubClient()
    result = service(client).ask(QUESTION, "sparse", generate=False)

    assert result.status == "retrieval_only" and result.answered_from is None
    assert client.calls == 0
    assert result.retrieved


def test_claims_sharing_a_source_share_its_footnote_number() -> None:
    a = Citation("a.pdf", 1, 0, 0, "q")
    b = Citation("b.pdf", 2, 1, 1, "q")
    answer = Answer(
        evidence="found",
        claims=(Claim("first", (a,)), Claim("second", (b, a))),
    )

    assert [numbers for _, numbers in numbered_claims(answer)] == [[1], [1, 2]]


# --- uploads and source selection ----------------------------------------


def uploading_service() -> DemoService:
    return DemoService(
        make_corpus(), client=StubClient(), embedder=ones_embedder(), reranker=FixedReranker()
    )


def test_an_uploaded_document_becomes_searchable(tmp_path: Path) -> None:
    demo = uploading_service()
    before = demo.chunk_count
    demo.retriever("sparse")  # built before the upload; must not be reused after it
    doc = tmp_path / "notes.txt"
    doc.write_text("the zebrafish optimizer uses a learning rate of 0.42", encoding="utf-8")

    result = demo.add_document(doc)

    assert result.filename == "notes.txt" and result.chunks >= 1
    assert demo.chunk_count == before + result.chunks
    assert demo.uploaded == ["notes.txt"]
    top = demo.ask("zebrafish optimizer", "sparse", generate=False).retrieved[0]
    assert top.source_filename == "notes.txt"
    # Vector ids continue after the corpus rather than colliding with it.
    assert top.vector_id >= len(TEXTS)


def test_uploading_a_duplicate_or_empty_file_is_rejected(tmp_path: Path) -> None:
    demo = uploading_service()
    duplicate = tmp_path / "1412.6980.pdf"
    duplicate.write_bytes(b"irrelevant")
    with pytest.raises(UploadError, match="already in the corpus"):
        demo.add_document(duplicate)

    empty = tmp_path / "empty.txt"
    empty.write_text("   ", encoding="utf-8")
    with pytest.raises(UploadError, match="no text"):
        demo.add_document(empty)
    assert demo.uploaded == []


def test_questions_search_only_the_selected_sources() -> None:
    texts = [
        (f, t)
        for f in ("a.txt", "b.txt")
        for t in ("the optimizer setting", "residual blocks", "image patches")
    ]
    chunks = [
        EmbeddedChunk(vector_id=i, chunk_index=i, page_number=1, text=t, source_filename=f)
        for i, (f, t) in enumerate(texts)
    ]
    corpus = EvalCorpus(chunks, np.ones((6, settings.embedding_dim), dtype="float32"), 600, 90)
    demo = DemoService(corpus, client=StubClient(), embedder=ones_embedder())

    only_b = demo.ask("optimizer", "sparse", generate=False, sources=["b.txt"])
    assert {c.source_filename for c in only_b.retrieved} == {"b.txt"}
    both = demo.ask("optimizer", "sparse", generate=False)
    assert {c.source_filename for c in both.retrieved} == {"a.txt", "b.txt"}


def test_asking_with_no_matching_source_is_an_error() -> None:
    with pytest.raises(NoSourcesError):
        service().ask("adam", "sparse", generate=False, sources=["missing.pdf"])
    with pytest.raises(NoSourcesError):
        DemoService(EvalCorpus.empty()).ask("adam", "sparse", generate=False)


def test_a_removed_source_is_no_longer_searched(tmp_path: Path) -> None:
    demo = uploading_service()
    doc = tmp_path / "notes.txt"
    doc.write_text("zebrafish optimizer", encoding="utf-8")
    demo.add_document(doc)
    demo.remove_document("notes.txt")
    assert demo.uploaded == [] and "notes.txt" not in demo.chunk_counts()
    top = demo.ask("zebrafish optimizer", "sparse", generate=False).retrieved
    assert all(c.source_filename != "notes.txt" for c in top)
    with pytest.raises(KeyError):
        demo.remove_document("notes.txt")


def test_the_first_upload_loads_the_reranker_so_timings_stay_fair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[str] = []

    class CountingReranker(FixedReranker):
        def __init__(self) -> None:
            super().__init__()
            loaded.append("reranker")

    monkeypatch.setattr("ui.service.Reranker", CountingReranker)
    demo = DemoService(make_corpus(), client=StubClient(), embedder=ones_embedder())
    doc = tmp_path / "notes.txt"
    doc.write_text("zebrafish optimizer", encoding="utf-8")
    demo.add_document(doc)
    demo.ask("zebrafish", "hybrid+rerank", generate=False)
    assert loaded == ["reranker"]  # once, at upload, and reused by the question


def test_a_short_rate_limit_is_waited_out_once_and_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []
    monkeypatch.setattr("ui.service.time.sleep", slept.append)
    limit = GenerationUnavailableError("busy", status_code=429, retry_after=7.0)
    client = StubClient(FOUND, error=limit, fail_on_call=1)
    result = service(client).ask(QUESTION, "sparse")

    assert result.status == "found" and client.calls == 2
    assert slept == [7.5] and result.waited_seconds == 7.5
    assert result.seconds < 7.5  # the wait is not part of the measured time


def test_a_long_rate_limit_is_reported_not_waited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ui.service.time.sleep", lambda _s: pytest.fail("should not wait"))
    limit = GenerationUnavailableError("busy", status_code=429, retry_after=600.0)
    result = service(StubClient(error=limit)).ask(QUESTION, "sparse")
    assert result.status == "error" and result.waited_seconds == 0


# --- understanding the question: planning, history, several searches -------


class StubPlanner:
    def __init__(self, plan: QueryPlan | None = None, error: Exception | None = None):
        self.plan = plan or QueryPlan(
            standalone_question="What is Adam's default beta2?",
            search_queries=["adam default settings", "residual learning"],
        )
        self.error = error
        self.prompts: list[str] = []

    def plan_queries(self, prompt: str) -> QueryPlan:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.plan


def planned(
    planner: StubPlanner, client: StubClient | None = None, **kwargs: object
) -> DemoService:
    return service(client or StubClient(), planner=planner, **kwargs)


def test_every_planned_search_is_run_and_the_results_merged() -> None:
    result = planned(StubPlanner()).ask("so what about that?", "sparse")

    assert result.standalone_question == "What is Adam's default beta2?"
    assert result.search_queries == ("adam default settings", "residual learning")
    # One passage per search (top_k=1), best of each, no duplicates.
    assert {c.source_filename for c in result.retrieved} == {"1412.6980.pdf", "1512.03385.pdf"}


def test_the_merged_passages_are_capped() -> None:
    planner = StubPlanner(
        QueryPlan(standalone_question="q", search_queries=["adam", "residual", "beta2"])
    )
    result = planned(planner, max_passages=2).ask("q", "sparse")
    assert len(result.retrieved) == 2


def test_the_answer_uses_the_complete_question_and_the_conversation() -> None:
    client = StubClient(FOUND)
    planner = StubPlanner()
    history = [Exchange("Which optimizer does the paper use?", "Adam [1].")]
    planned(planner, client).ask("so what is its beta2?", "sparse", history=history)

    assert "User: Which optimizer does the paper use?" in planner.prompts[0]
    assert "QUESTION: What is Adam's default beta2?" in client.prompts[0]
    assert "CONVERSATION SO FAR" in client.prompts[0]


def test_only_the_last_few_turns_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "history_turns", 2)
    planner = StubPlanner()
    history = [Exchange(f"question {i}?", f"answer {i}") for i in range(5)]
    planned(planner).ask("q", "sparse", history=history)
    assert "question 4?" in planner.prompts[0] and "question 2?" not in planner.prompts[0]


def test_the_plan_is_reused_across_strategies() -> None:
    planner = StubPlanner()
    svc = planned(planner)
    first = svc.ask("q", "sparse")
    second = svc.ask("q", "dense")

    assert len(planner.prompts) == 1
    assert not first.plan_cached and second.plan_cached
    assert second.search_queries == first.search_queries


def test_a_planner_outage_falls_back_to_the_question_as_typed() -> None:
    planner = StubPlanner(error=GenerationUnavailableError("busy", status_code=503))
    result = planned(planner).ask(QUESTION, "sparse")

    assert result.status == "found"
    assert result.search_queries == (QUESTION,) and result.standalone_question == QUESTION


def test_retrieval_only_mode_does_not_plan() -> None:
    planner = StubPlanner()
    result = planned(planner).ask(QUESTION, "sparse", generate=False)
    assert planner.prompts == [] and result.search_queries == (QUESTION,)


def test_strategy_time_is_retrieval_answer_and_fallback() -> None:
    result = planned(StubPlanner(), StubClient(NOT_FOUND, FOUND)).ask(QUESTION, "sparse")
    assert result.fallback is not None
    assert result.strategy_seconds == pytest.approx(
        result.retrieval_seconds + result.answer_seconds + result.fallback.seconds
    )


def test_repeated_short_rate_limits_are_waited_out_within_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []
    monkeypatch.setattr("ui.service.time.sleep", slept.append)
    limit = GenerationUnavailableError("busy", status_code=429, retry_after=4.0)
    client = StubClient(FOUND, error=limit, fail_on_calls=(1, 2))
    result = service(client, rate_limit_max_wait=10.0).ask(QUESTION, "sparse")

    assert result.status == "found" and client.calls == 3
    assert slept == [4.5, 4.5] and result.waited_seconds == 9.0


def test_rate_limits_beyond_the_budget_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ui.service.time.sleep", lambda _s: None)
    limit = GenerationUnavailableError("busy", status_code=429, retry_after=4.0)
    client = StubClient(error=limit)  # fails every time
    result = service(client, rate_limit_max_wait=10.0).ask(QUESTION, "sparse")
    assert result.status == "error" and client.calls == 3  # two waits fit, the third does not


def test_a_long_document_sends_the_full_pages_of_the_first_passages_first() -> None:
    # Page 1: three passages, only one of them retrieved; page 2: one unrelated passage.
    rows = [
        ("Semester I total credits 17", 1),
        ("Semester II total credits 24", 1),
        ("Semester III total credits 25", 1),
        ("Library opening hours are 9 to 5", 2),
    ]
    chunks = [
        EmbeddedChunk(vector_id=i, chunk_index=i, page_number=page, text=t, source_filename="b.pdf")
        for i, (t, page) in enumerate(rows)
    ]
    corpus = EvalCorpus(chunks, np.ones((4, settings.embedding_dim), dtype="float32"), 600, 90)
    page_one = sum(len(t) for t, page in rows if page == 1)
    svc = DemoService(
        corpus,
        client=StubClient(),
        embedder=ones_embedder(),
        fallback_max_chars=page_one + 5,  # room for page 1 only
    )
    seed = svc.retriever("sparse").retrieve("semester II", 1)
    assert [c.vector_id for c in seed] == [1]

    passages, total = svc.document_passages("semester II", seed=seed)
    assert total == 4
    assert [p.vector_id for p in passages] == [0, 1, 2]  # the whole of page 1, in order


def test_consecutive_pages_with_most_hits_are_read_first() -> None:
    from ui.service import _pages_to_read

    def hit(page: int) -> RetrievedChunk:
        return RetrievedChunk(0, "", page, 0, "b.pdf", 0.0)

    # The booklet case: page 76 ranks first but is a single stray hit, while
    # pages 6, 7, 8 hold most hits between them (the semester plan).
    seed = [hit(76), hit(8), hit(364), hit(6), hit(8), hit(7), hit(8), hit(17)]
    order = [page for _, page in _pages_to_read(seed)]
    assert order[:5] == [6, 7, 8, 5, 9]  # the run, then a page either side
    assert order.index(76) < order.index(364)  # ties: better rank first
    # A one-page gap is bridged: hits on 10 and 12 read 11 as well.
    assert [p for _, p in _pages_to_read([hit(10), hit(12)])][:3] == [10, 11, 12]


def test_the_daily_token_limit_is_explained_as_daily() -> None:
    from ui.service import explain_outage

    daily = GenerationUnavailableError(
        "Groq request failed (429): Rate limit reached ... on tokens per day (TPD): Limit 200000",
        status_code=429,
        retry_after=404.0,
    )
    message = explain_outage(daily)
    assert "daily" in message and "about 7 min" in message
    minute = GenerationUnavailableError("tokens per minute", status_code=429, retry_after=5.0)
    assert "a minute" in explain_outage(minute)
