"""The notebook's decision logic: retrieve, answer, and fall back to the whole document.

One question goes through up to three steps:

1. **Retrieve.** The chosen strategy picks the 5 most relevant passages from
   the selected sources. Three strategies, one per category:

   - Uninformed: keyword search (BM25). Counts shared words; no idea what
     they mean.
   - Informed: semantic search (BGE embeddings + FAISS). Compares meanings,
     so a paraphrase still matches.
   - Informed + reranked: hybrid + cross-encoder. Keyword and semantic lists
     fused (RRF), then re-scored by a model that reads question and passage
     together.

2. **Answer.** The LLM answers only from those passages, citing each claim.
3. **Whole-document fallback.** If the passages do not answer the question
   (`not_found` or `partial`), the LLM is asked again with the whole selected
   document as its sources (up to `settings.fallback_max_chars`; a longer
   document is cut to its best-ranked passages). The answer still comes only
   from the document, but it costs a second, larger LLM call, so a strategy
   that retrieves badly is visibly slower. The timings of each step are
   returned so strategies can be compared.

Kept free of FastAPI so it is unit-tested like the rest of the project.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from app.core.config import settings
from app.core.corpus import title_for
from app.generation.gemini import GenerationUnavailableError, StructuredClient, generate_answer
from app.generation.schema import Answer, Citation, Claim
from app.ingestion.embedder import Embedder
from app.ingestion.parsers import PageContent, parse_document
from app.ingestion.pipeline import EmbeddedChunk, ingest_document
from app.retrieval.base import RetrievedChunk, Retriever
from app.retrieval.reranker import Reranker
from eval.harness.corpus_index import EvalCorpus

Family = Literal["uninformed", "informed", "reranked"]


@dataclass(frozen=True)
class Strategy:
    key: str  # an eval-harness strategy name, so the app and the ablation table match
    label: str
    family: Family
    family_label: str
    blurb: str


STRATEGIES: tuple[Strategy, ...] = (
    Strategy(
        "sparse",
        "Keyword search (BM25)",
        "uninformed",
        "Uninformed",
        "Matches the question's words literally. Knows nothing about meaning.",
    ),
    Strategy(
        "dense",
        "Semantic search (embeddings)",
        "informed",
        "Informed",
        "An embedding model compares meanings, so a paraphrase still matches.",
    ),
    Strategy(
        "hybrid+rerank",
        "Hybrid + reranker",
        "reranked",
        "Informed + reranked",
        "Keyword and semantic results fused, then re-scored by a cross-encoder.",
    ),
)
STRATEGY_BY_KEY = {s.key: s for s in STRATEGIES}
DEFAULT_STRATEGY = "hybrid+rerank"

Status = Literal["found", "partial", "not_found", "retrieval_only", "error"]
_RANK = {"not_found": 0, "partial": 1, "found": 2}


class UploadError(ValueError):
    """An upload that cannot be added: duplicate name or nothing to index."""


class NoSourcesError(ValueError):
    """A question was asked with no (known) source selected, so there is nothing to search."""


@dataclass(frozen=True)
class UploadResult:
    filename: str
    chunks: int
    ocr_pages: int = 0  # pages whose text was read by OCR


@dataclass(frozen=True)
class Fallback:
    """The whole-document second pass, when the top passages did not answer."""

    passages_read: int
    total_passages: int
    seconds: float
    # The status the first answer (from the top passages) had.
    first_status: Literal["partial", "not_found"]
    # Whether the shown answer is the whole-document one (False when it was no
    # better than the first, or when the second call failed).
    used: bool = False
    error: str | None = None  # the second call failed; the first answer is kept

    @property
    def truncated(self) -> bool:
        return self.passages_read < self.total_passages


@dataclass(frozen=True)
class DemoResult:
    question: str
    strategy: str
    retrieved: tuple[RetrievedChunk, ...]
    # None when answer writing was switched off, or when the LLM was unavailable.
    answer: Answer | None
    error: str | None
    retrieval_seconds: float
    answer_seconds: float  # the first LLM call, from the top passages
    fallback: Fallback | None
    seconds: float  # everything, end to end, minus any rate-limit wait
    # Time spent waiting out the LLM's rate limit; excluded from every timing.
    waited_seconds: float = 0.0

    @property
    def status(self) -> Status:
        if self.answer is None:
            return "error" if self.error is not None else "retrieval_only"
        return self.answer.evidence

    @property
    def answered_from(self) -> Literal["passages", "document"] | None:
        """Where the shown answer came from."""
        if self.answer is None:
            return None
        return "document" if self.fallback is not None and self.fallback.used else "passages"


def numbered_claims(answer: Answer) -> list[tuple[Claim, list[int]]]:
    """Each claim with the 1-based numbers of its sources in `answer.citations`.

    `answer.citations` is de-duplicated, so two claims citing the same chunk
    share a number, which is what a reader expects from footnotes.
    """
    position = {_key(c): i for i, c in enumerate(answer.citations, start=1)}
    return [
        (claim, sorted({position[_key(c)] for c in claim.citations})) for claim in answer.claims
    ]


def _key(citation: Citation) -> tuple[str, int, int]:
    return (citation.source_filename, citation.page_number, citation.chunk_index)


def paper_title(source_filename: str) -> str:
    return title_for(source_filename)


def explain_outage(error: GenerationUnavailableError) -> str:
    if error.status_code == 429:
        return (
            "The LLM's free-tier rate limit was hit (about 8,000 tokens a minute). "
            "Wait a minute and ask again. Showing the retrieved passages only."
        )
    if error.status_code == 503:
        return "The LLM is overloaded right now (503). Try again in a minute."
    return f"The LLM could not be reached ({error}). Showing the retrieved passages only."


def _as_retrieved(chunk: EmbeddedChunk, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(
        vector_id=chunk.vector_id,
        text=chunk.text,
        page_number=chunk.page_number,
        chunk_index=chunk.chunk_index,
        source_filename=chunk.source_filename,
        score=score,
    )


class _Timed:
    """Runs LLM calls, waiting out one short rate limit, and keeps the time apart."""

    def __init__(self, client: StructuredClient | None, max_wait: float):
        self._client = client
        self._max_wait = max_wait
        self.waited = 0.0

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> tuple[Answer, float]:
        """(answer, seconds the successful call took). Raises the outage if it persists."""
        for attempt in (1, 2):
            started = time.perf_counter()
            try:
                answer = generate_answer(question, chunks, client=self._client)
                return answer, time.perf_counter() - started
            except GenerationUnavailableError as outage:
                wait = outage.retry_after
                if attempt == 2 or outage.status_code != 429 or wait is None:
                    raise
                if wait > self._max_wait:
                    raise
                time.sleep(wait + 0.5)
                self.waited += wait + 0.5
        raise AssertionError("unreachable")


class DemoService:
    def __init__(
        self,
        corpus: EvalCorpus,
        *,
        reranker: Reranker | None = None,
        client: StructuredClient | None = None,
        embedder: Embedder | None = None,
        top_k: int | None = None,
        fallback_max_chars: int | None = None,
        rate_limit_max_wait: float | None = None,
    ):
        self._corpus = corpus
        self._embedder = embedder
        self._uploaded: list[str] = []
        # Guards swapping the corpus on upload against a question being answered
        # at the same moment (the API serves requests on a thread pool).
        self._lock = threading.Lock()
        # One cross-encoder, loaded on first use and shared by every selection.
        self._reranker = reranker
        self._client = client
        self._top_k = top_k if top_k is not None else settings.top_k
        self._fallback_max_chars = (
            fallback_max_chars if fallback_max_chars is not None else settings.fallback_max_chars
        )
        self._max_wait = (
            rate_limit_max_wait
            if rate_limit_max_wait is not None
            else settings.rate_limit_max_wait_seconds
        )
        # Keyed by (strategy, selected sources); None means "every source".
        self._retrievers: dict[tuple[str, frozenset[str] | None], Retriever] = {}

    @property
    def chunk_count(self) -> int:
        return len(self._corpus.chunks)

    def chunk_counts(self) -> dict[str, int]:
        """Number of chunks per source filename."""
        counts: dict[str, int] = {}
        for chunk in self._corpus.chunks:
            counts[chunk.source_filename] = counts.get(chunk.source_filename, 0) + 1
        return counts

    @property
    def uploaded(self) -> list[str]:
        """Filenames added with `add_document`, in upload order."""
        return list(self._uploaded)

    def _selection(self, sources: Collection[str] | None) -> EvalCorpus:
        corpus = self._corpus if sources is None else self._corpus.subset(sources)
        if not corpus.chunks:
            raise NoSourcesError("no sources selected: add or tick a source first")
        return corpus

    def retriever(self, strategy: str, sources: Collection[str] | None = None) -> Retriever:
        """The retriever for `strategy`, searching only `sources` (all when None).

        A subset gets its own index rather than filtering a shared one after the
        fact: filtering top-k results would silently return fewer than k
        passages whenever the other sources crowd the selected one out.
        """
        selected = frozenset(sources) if sources is not None else None
        key = (strategy, selected)
        with self._lock:
            if key not in self._retrievers:
                corpus = self._selection(selected)
                if strategy.endswith("+rerank") and self._reranker is None:
                    self._reranker = Reranker()
                self._retrievers[key] = corpus.build_retriever(
                    # The fallback ranks with plain hybrid: cheap over every passage.
                    "hybrid" if strategy == "fallback" else strategy,
                    reranker=self._reranker,
                    embedder=self._embedder,
                    # The fallback ranks every passage, so its lists must not stop at 20.
                    candidate_k=len(corpus.chunks) if strategy == "fallback" else None,
                )
            return self._retrievers[key]

    def remove_document(self, filename: str) -> None:
        """Drop one source. Raises KeyError if it is not in the corpus."""
        with self._lock:
            if filename not in {c.source_filename for c in self._corpus.chunks}:
                raise KeyError(filename)
            keep = [c.source_filename for c in self._corpus.chunks if c.source_filename != filename]
            self._corpus = self._corpus.subset(keep)
            self._retrievers.clear()
            if filename in self._uploaded:
                self._uploaded.remove(filename)

    def add_document(self, path: Path, pages: list[PageContent] | None = None) -> UploadResult:
        """Parse, chunk and embed one file and make it searchable.

        In memory only: the upload is gone when the process restarts, and it
        never touches `data/papers/`. Uploads are parsed with OCR and table
        detection on. Raises `UploadError` for a duplicate filename or a file
        with no text, and the parser's `UnsupportedFormatError` for an unknown
        extension. Pass `pages` if the caller already parsed the file.
        """
        known = {chunk.source_filename for chunk in self._corpus.chunks}
        if path.name in known:
            raise UploadError(f"{path.name} is already in the corpus")

        if pages is None:
            pages = parse_document(path, ocr=True, tables=True)
        start = max((c.vector_id for c in self._corpus.chunks), default=-1) + 1
        result = ingest_document(
            path,
            embedder=self._embedder,
            chunk_size=self._corpus.chunk_size,
            chunk_overlap=self._corpus.chunk_overlap,
            start_vector_id=start,
            pages=pages,
        )
        if not result.chunks:
            raise UploadError(f"no text could be extracted from {path.name}")
        if self._reranker is None:
            # Load the cross-encoder now (~10 s, once) so the first question with
            # the reranker does not count model loading as retrieval time.
            self._reranker = Reranker()
            self._reranker.score("warm up", ["warm up"])

        with self._lock:
            old = self._corpus
            self._corpus = EvalCorpus(
                old.chunks + result.chunks,
                np.vstack([old.vectors, result.vectors]),
                old.chunk_size,
                old.chunk_overlap,
            )
            self._retrievers.clear()
            self._uploaded.append(path.name)
        ocr_pages = sum(page.ocr for page in pages)
        return UploadResult(filename=path.name, chunks=len(result.chunks), ocr_pages=ocr_pages)

    def document_passages(
        self, question: str, sources: Collection[str] | None = None
    ) -> tuple[list[RetrievedChunk], int]:
        """The whole selection in reading order, cut to the fallback budget.

        Returns (passages, total passages in the selection). When the selection
        is longer than the budget, passages are kept in order of a hybrid
        (keyword + semantic) ranking until the budget is spent, then put back
        into reading order.
        """
        corpus = self._selection(sources)
        chunks = corpus.chunks
        if sum(len(c.text) for c in chunks) <= self._fallback_max_chars:
            return [_as_retrieved(c) for c in chunks], len(chunks)

        ranked = self.retriever("fallback", sources).retrieve(question, len(chunks))
        kept: list[RetrievedChunk] = []
        used = 0
        for chunk in ranked:
            if used + len(chunk.text) > self._fallback_max_chars:
                continue
            kept.append(chunk)
            used += len(chunk.text)
        order = {c.vector_id: i for i, c in enumerate(chunks)}
        kept.sort(key=lambda c: order[c.vector_id])
        return kept, len(chunks)

    def ask(
        self,
        question: str,
        strategy: str,
        *,
        generate: bool = True,
        sources: Collection[str] | None = None,
    ) -> DemoResult:
        """Retrieve with `strategy` from `sources` (every source when None), then answer.

        Raises `NoSourcesError` when the selection contains no indexed text,
        and `ValueError` for an unknown strategy.
        """
        if strategy not in STRATEGY_BY_KEY:
            raise ValueError(f"unknown strategy {strategy!r}")
        started = time.perf_counter()
        retriever = self.retriever(strategy, sources)
        retrieved = retriever.retrieve(question, self._top_k)
        retrieval_seconds = time.perf_counter() - started

        llm = _Timed(self._client, self._max_wait)

        def result(
            answer: Answer | None,
            answer_seconds: float = 0.0,
            fallback: Fallback | None = None,
            error: str | None = None,
        ) -> DemoResult:
            return DemoResult(
                question=question,
                strategy=strategy,
                retrieved=tuple(retrieved),
                answer=answer,
                error=error,
                retrieval_seconds=retrieval_seconds,
                answer_seconds=answer_seconds,
                fallback=fallback,
                seconds=time.perf_counter() - started - llm.waited,
                waited_seconds=llm.waited,
            )

        if not generate:
            return result(None)

        try:
            first, answer_seconds = llm.answer(question, retrieved)
        except GenerationUnavailableError as outage:
            return result(None, error=explain_outage(outage))
        if first.evidence == "found":
            return result(first, answer_seconds)

        # The top passages fell short: read the whole document.
        first_status: Literal["partial", "not_found"] = first.evidence
        document, total = self.document_passages(question, sources)
        if {c.vector_id for c in document} <= {c.vector_id for c in retrieved}:
            # The passages already were the whole document; reading it again adds nothing.
            return result(first, answer_seconds)
        try:
            second, fallback_seconds = llm.answer(question, document)
        except GenerationUnavailableError as outage:
            failed = Fallback(len(document), total, 0.0, first_status, error=explain_outage(outage))
            return result(first, answer_seconds, failed)
        better = _RANK[second.evidence] >= _RANK[first.evidence]
        fallback = Fallback(len(document), total, fallback_seconds, first_status, used=better)
        return result(second if better else first, answer_seconds, fallback)
