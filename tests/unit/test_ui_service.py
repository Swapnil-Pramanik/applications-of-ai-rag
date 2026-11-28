"""The notebook's decision logic (search, then answer), tested without models or an LLM.

Uses BFS and DFS (no embedding needed) and a constant-vector embedder stub for
the informed algorithms; the LLM is a stub that goes in through the same
parameter production uses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.core.config import settings
from app.generation.gemini import GenerationUnavailableError
from app.generation.schema import Answer, Citation, Claim, ModelAnswer, ModelClaim
from app.ingestion.embedder import Embedder
from app.ingestion.pipeline import EmbeddedChunk
from app.search.algorithms import ALGORITHMS
from eval.harness.corpus_index import EvalCorpus
from ui.service import (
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


class StubClient:
    def __init__(self, answer: ModelAnswer | None = None, error: Exception | None = None):
        self._answer = answer or ModelAnswer(
            evidence="found", claims=[ModelClaim(text="Beta2 is 0.999.", source_ids=[1])]
        )
        self._error = error
        self.calls = 0

    def generate(self, prompt: str) -> ModelAnswer:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._answer


class OnesModel:
    """Embedding stub: every text maps to the same unit-ish vector."""

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.ones((len(texts), settings.embedding_dim), dtype=np.float32)


def ones_embedder() -> Embedder:
    return Embedder(model=OnesModel())  # type: ignore[arg-type]


def service(client: StubClient | None = None) -> DemoService:
    return DemoService(make_corpus(), client=client or StubClient(), embedder=ones_embedder())


QUESTION = "adam beta2 default"


def test_a_found_answer_has_citations_and_search_costs() -> None:
    result = service().ask(QUESTION, "bfs")

    assert result.status == "found"
    assert result.answer is not None and result.answer.citations
    assert result.retrieved and result.search.nodes_expanded > 0
    assert result.retrieved[0].source_filename == "1412.6980.pdf"


def test_not_found_is_reported_with_the_models_own_answer_not_refused() -> None:
    client = StubClient(
        ModelAnswer(evidence="not_found", missing="not stated", general_answer="Probably 0.999.")
    )
    result = service(client=client).ask(QUESTION, "best_first")

    assert result.status == "not_found"
    assert client.calls == 1
    assert result.answer is not None and result.answer.general_answer == "Probably 0.999."


def test_search_only_mode_spends_no_llm_call() -> None:
    client = StubClient()
    result = service(client=client).ask(QUESTION, "dfs", generate=False)

    assert result.status == "search_only"
    assert client.calls == 0
    assert result.retrieved


def test_a_quota_error_is_an_error_and_keeps_the_search() -> None:
    client = StubClient(error=GenerationUnavailableError("quota", status_code=429))
    result = service(client=client).ask(QUESTION, "bfs")

    assert result.status == "error"
    assert result.error is not None and "quota" in result.error
    assert result.retrieved


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_every_algorithm_runs_through_the_service(algorithm: str) -> None:
    result = service().ask(QUESTION, algorithm, generate=False)
    assert result.algorithm == algorithm
    assert 0 < len(result.retrieved) <= 3


def test_an_unknown_algorithm_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown algorithm"):
        service().ask(QUESTION, "dijkstra")


def test_trees_are_built_once_per_selection() -> None:
    svc = service()
    assert svc.tree() is svc.tree()
    assert svc.tree(["1412.6980.pdf"]) is not svc.tree()


def test_claims_sharing_a_source_share_its_footnote_number() -> None:
    a = Citation("a.pdf", 1, 0, 0, "q")
    b = Citation("b.pdf", 2, 1, 1, "q")
    answer = Answer(
        evidence="found",
        claims=(Claim("first", (a,)), Claim("second", (b, a))),
    )

    assert [numbers for _, numbers in numbered_claims(answer)] == [[1], [1, 2]]


def uploading_service() -> DemoService:
    return DemoService(make_corpus(), client=StubClient(), embedder=ones_embedder())


def test_an_uploaded_document_becomes_searchable(tmp_path: Path) -> None:
    demo = uploading_service()
    before = demo.chunk_count
    demo.tree()  # built before the upload; must not be reused after it
    doc = tmp_path / "notes.txt"
    doc.write_text("the zebrafish optimizer uses a learning rate of 0.42", encoding="utf-8")

    result = demo.add_document(doc)

    assert result.filename == "notes.txt" and result.chunks >= 1
    assert demo.chunk_count == before + result.chunks
    assert demo.uploaded == ["notes.txt"]
    top = demo.ask("zebrafish optimizer", "bfs", generate=False).retrieved[0]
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

    only_b = demo.ask("optimizer", "bfs", generate=False, sources=["b.txt"])
    assert {c.source_filename for c in only_b.retrieved} == {"b.txt"}
    both = demo.ask("optimizer", "bfs", generate=False)
    assert {c.source_filename for c in both.retrieved} == {"a.txt", "b.txt"}


def test_asking_with_no_matching_source_is_an_error() -> None:
    with pytest.raises(NoSourcesError):
        service().ask("adam", "bfs", generate=False, sources=["missing.pdf"])
    with pytest.raises(NoSourcesError):
        DemoService(EvalCorpus.empty()).ask("adam", "bfs", generate=False)


def test_a_removed_source_is_no_longer_searched(tmp_path: Path) -> None:
    demo = uploading_service()
    doc = tmp_path / "notes.txt"
    doc.write_text("zebrafish optimizer", encoding="utf-8")
    demo.add_document(doc)
    demo.remove_document("notes.txt")
    assert demo.uploaded == [] and "notes.txt" not in demo.chunk_counts()
    top = demo.ask("zebrafish optimizer", "bfs", generate=False).retrieved
    assert all(c.source_filename != "notes.txt" for c in top)
    with pytest.raises(KeyError):
        demo.remove_document("notes.txt")
