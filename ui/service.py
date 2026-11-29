"""The notebook's decision logic: retrieve, answer, and fall back to the whole document.

One question goes through up to four steps:

0. **Understand.** One small LLM call (`app/generation/planner.py`) rewrites a
   follow-up into a complete question using the conversation so far, and
   splits it into 1-3 searches (one per fact the answer needs). Cached per
   question + conversation, so Compare mode plans once for all strategies.
1. **Retrieve.** The chosen strategy picks the 5 most relevant passages from
   the selected sources. Three strategies, one per category:

   - Uninformed: keyword search (BM25). Counts shared words; no idea what
     they mean.
   - Informed: semantic search (BGE embeddings + FAISS). Compares meanings,
     so a paraphrase still matches.
   - Informed + reranked: hybrid + cross-encoder. Keyword and semantic lists
     fused (RRF), then re-scored by a model that reads question and passage
     together.

   Every planned search is run and the results merged (up to
   `settings.max_passages`).
2. **Answer.** The LLM answers from those passages, citing each claim. It may
   reason over them (add up, compare, compute percentages) but never brings
   in outside facts.
3. **Whole-document fallback.** If the passages do not answer the question
   (`not_found` or `partial`), the LLM is asked again with the whole selected
   document as its sources (up to `settings.fallback_max_chars`; for a longer
   document, the full pages the passages came from, then the best-ranked
   passages: see `document_passages`). The answer still comes only
   from the document, but it costs a second, larger LLM call, so a strategy
   that retrieves badly is visibly slower. The timings of each step are
   returned so strategies can be compared.

Kept free of FastAPI so it is unit-tested like the rest of the project.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np

from app.core.config import settings
from app.core.corpus import title_for
from app.generation.gemini import GenerationUnavailableError, StructuredClient, generate_answer
from app.generation.planner import PlannerClient, QueryPlan, build_plan_prompt
from app.generation.schema import Answer, Citation, Claim, Exchange
from app.ingestion.embedder import Embedder
from app.ingestion.parsers import PageContent, Progress, parse_document
from app.ingestion.pipeline import EmbeddedChunk, ingest_document
from app.retrieval.base import RetrievedChunk, Retriever
from app.retrieval.reranker import Reranker
from eval.harness.corpus_index import EvalCorpus

Family = Literal["uninformed", "informed", "reranked"]
T = TypeVar("T")
PLAN_CACHE_SIZE = 64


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
    figures: int = 0  # charts and diagrams read into passages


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
    # Query planning: the complete question and the searches actually run.
    standalone_question: str = ""
    search_queries: tuple[str, ...] = ()
    plan_seconds: float = 0.0
    plan_cached: bool = False  # planned earlier for the same question (e.g. Compare mode)

    @property
    def strategy_seconds(self) -> float:
        """Retrieval + answer + whole-document read: the part that depends on the strategy."""
        return (
            self.retrieval_seconds
            + self.answer_seconds
            + (self.fallback.seconds if self.fallback else 0.0)
        )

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
    if error.status_code == 429 and "per day" in str(error):
        minutes = max(1, round(error.retry_after / 60)) if error.retry_after else None
        wait = (
            f" It frees up gradually; try again in about {minutes} min."
            if minutes
            else " It frees up gradually over the day."
        )
        return (
            "The LLM's free daily token allowance (Groq: 200,000 tokens a day) is used up."
            + wait
            + " Showing the retrieved passages only."
        )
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


def _pages_to_read(seed: Collection[RetrievedChunk]) -> list[tuple[str, int]]:
    """Pages to send whole, most relevant first.

    Retrieved passages often cluster on a few consecutive pages (a semester
    plan on pages 6-8, say) while stray hits land on single pages elsewhere.
    So pages are grouped into runs of consecutive pages (a gap of one page is
    bridged), each run is scored by how many retrieved passages it holds
    (ties: the better rank first), and runs are read best first: the run's
    pages, then the page either side of it, because tables and lists continue
    across page breaks.
    """
    hits: dict[tuple[str, int], list[int]] = {}
    for rank, chunk in enumerate(seed):
        hits.setdefault((chunk.source_filename, chunk.page_number), []).append(rank)

    runs: list[list[tuple[str, int]]] = []
    for page in sorted(hits):
        last = runs[-1][-1] if runs else None
        if last is not None and last[0] == page[0] and page[1] - last[1] <= 2:
            runs[-1] += [(page[0], n) for n in range(last[1] + 1, page[1] + 1)]
        else:
            runs.append([page])

    def score(run: list[tuple[str, int]]) -> tuple[int, int]:
        ranks = [r for page in run for r in hits.get(page, [])]
        return (-len(ranks), min(ranks))

    order: list[tuple[str, int]] = []
    for run in sorted(runs, key=score):
        (filename, first_page), (_, last_page) = run[0], run[-1]
        order += run + [(filename, first_page - 1), (filename, last_page + 1)]
    return list(dict.fromkeys(page for page in order if page[1] >= 1))


class _Timed:
    """Runs LLM calls, waiting out one short rate limit, and keeps the time apart."""

    def __init__(self, client: StructuredClient | None, max_wait: float):
        self._client = client
        self._max_wait = max_wait
        self.waited = 0.0

    def call(self, fn: Callable[[], T]) -> tuple[T, float]:
        """(result, seconds the successful call took).

        Groq refills its per-minute token budget continuously and says how long
        to wait (`retry-after`), so a rate-limited call is retried after that
        wait, as long as this question's total wait stays within `max_wait`.
        Any other failure, or a longer wait, is raised.
        """
        while True:
            started = time.perf_counter()
            try:
                return fn(), time.perf_counter() - started
            except GenerationUnavailableError as outage:
                wait = outage.retry_after
                if outage.status_code != 429 or wait is None:
                    raise
                if self.waited + wait + 0.5 > self._max_wait:
                    raise
                time.sleep(wait + 0.5)
                self.waited += wait + 0.5

    def answer(
        self, question: str, chunks: list[RetrievedChunk], history: list[Exchange]
    ) -> tuple[Answer, float]:
        return self.call(
            lambda: generate_answer(question, chunks, client=self._client, history=history)
        )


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
        planner: PlannerClient | None = None,
        max_passages: int | None = None,
    ):
        """`planner` plans queries; when it is None it defaults to the configured
        LLM, except when a stub `client` is injected (tests), where planning is
        off unless a planner is passed too."""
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
        self._planner = planner
        self._plan_enabled = settings.query_planning and (planner is not None or client is None)
        self._max_passages = max_passages if max_passages is not None else settings.max_passages
        self._plans: OrderedDict[tuple[str, tuple[Exchange, ...]], tuple[QueryPlan, float]] = (
            OrderedDict()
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

    def add_document(
        self,
        path: Path,
        pages: list[PageContent] | None = None,
        progress: Progress | None = None,
    ) -> UploadResult:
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
            pages = (
                parse_document(path, ocr=True, tables=True)
                if progress is None
                else parse_document(path, ocr=True, tables=True, progress=progress)
            )
        start = max((c.vector_id for c in self._corpus.chunks), default=-1) + 1
        result = ingest_document(
            path,
            embedder=self._embedder,
            chunk_size=self._corpus.chunk_size,
            chunk_overlap=self._corpus.chunk_overlap,
            start_vector_id=start,
            pages=pages,
            progress=progress,
        )
        if not result.chunks:
            raise UploadError(f"no text could be extracted from {path.name}")
        if self._reranker is None:
            if progress is not None:
                progress("finishing", 0, 1)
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
        return UploadResult(
            filename=path.name,
            chunks=len(result.chunks),
            ocr_pages=sum(page.ocr for page in pages),
            figures=sum(page.figure for page in pages),
        )

    def document_passages(
        self,
        question: str,
        sources: Collection[str] | None = None,
        seed: Collection[RetrievedChunk] = (),
    ) -> tuple[list[RetrievedChunk], int]:
        """More of the document for the second pass, in reading order, within the budget.

        Returns (passages, total passages in the selection).

        - A selection that fits the budget is sent whole.
        - Otherwise ("small-to-big"): first the **full pages** the first pass's
          passages (`seed`) came from, the pages most of them point to first,
          plus the pages next to the top two (see `_pages_to_read`). Retrieval
          finds the right page but only a 600-character slice of it; a table
          or list that fills the page, or runs onto the next (a semester plan,
          say), needs the rest. Then the remaining room is filled with
          passages in order of a hybrid (keyword + semantic) ranking.
        """
        corpus = self._selection(sources)
        chunks = corpus.chunks
        if sum(len(c.text) for c in chunks) <= self._fallback_max_chars:
            return [_as_retrieved(c) for c in chunks], len(chunks)

        kept: dict[int, RetrievedChunk] = {}
        used = 0

        def take(chunk: RetrievedChunk) -> None:
            nonlocal used
            if chunk.vector_id not in kept and used + len(chunk.text) <= self._fallback_max_chars:
                kept[chunk.vector_id] = chunk
                used += len(chunk.text)

        pages: dict[tuple[str, int], list[EmbeddedChunk]] = {}
        for c in chunks:
            pages.setdefault((c.source_filename, c.page_number), []).append(c)
        for page in _pages_to_read(seed):
            whole = pages.get(page, [])
            if used + sum(len(c.text) for c in whole) <= self._fallback_max_chars:
                for c in whole:
                    take(_as_retrieved(c))

        for chunk in self.retriever("fallback", sources).retrieve(question, len(chunks)):
            take(chunk)
        order = {c.vector_id: i for i, c in enumerate(chunks)}
        return sorted(kept.values(), key=lambda c: order[c.vector_id]), len(chunks)

    def _plan(
        self, question: str, history: list[Exchange], llm: _Timed
    ) -> tuple[QueryPlan, float, bool]:
        """(plan, seconds, cached). Without a planner, the question is its own only search."""
        if not self._plan_enabled:
            return QueryPlan(standalone_question=question, search_queries=[question]), 0.0, False
        key = (question, tuple(history))
        if key in self._plans:
            plan, seconds = self._plans[key]
            self._plans.move_to_end(key)
            return plan, seconds, True
        if self._planner is None:
            from app.generation.llm import planner_client

            self._planner = planner_client()
        planner = self._planner
        plan, seconds = llm.call(lambda: planner.plan_queries(build_plan_prompt(question, history)))
        self._plans[key] = (plan, seconds)
        if len(self._plans) > PLAN_CACHE_SIZE:
            self._plans.popitem(last=False)
        return plan, seconds, False

    def _retrieve(self, retriever: Retriever, queries: list[str]) -> list[RetrievedChunk]:
        """Run every search and merge round-robin (best of each first), without duplicates."""
        per_query = [retriever.retrieve(query, self._top_k) for query in queries]
        if len(per_query) == 1:
            return per_query[0]
        merged: dict[int, RetrievedChunk] = {}
        for rank in range(self._top_k):
            for results in per_query:
                if rank < len(results):
                    merged.setdefault(results[rank].vector_id, results[rank])
        return list(merged.values())[: self._max_passages]

    def ask(
        self,
        question: str,
        strategy: str,
        *,
        generate: bool = True,
        sources: Collection[str] | None = None,
        history: list[Exchange] | None = None,
    ) -> DemoResult:
        """Understand, retrieve with `strategy` from `sources` (all when None), then answer.

        `history` is the earlier turns of this conversation, oldest first.
        Raises `NoSourcesError` when the selection contains no indexed text,
        and `ValueError` for an unknown strategy.
        """
        if strategy not in STRATEGY_BY_KEY:
            raise ValueError(f"unknown strategy {strategy!r}")
        turns = list(history or [])[-settings.history_turns :]
        started = time.perf_counter()
        llm = _Timed(self._client, self._max_wait)
        retriever = self.retriever(strategy, sources)  # raises NoSourcesError before any LLM call

        plan_error: str | None = None
        if generate:
            try:
                plan, plan_seconds, plan_cached = self._plan(question, turns, llm)
            except GenerationUnavailableError as outage:
                # Planning is a help, not a requirement: search with the question as typed.
                plan = QueryPlan(standalone_question=question, search_queries=[question])
                plan_seconds, plan_cached = 0.0, False
                plan_error = explain_outage(outage)
        else:
            plan = QueryPlan(standalone_question=question, search_queries=[question])
            plan_seconds, plan_cached = 0.0, False
        complete = plan.standalone_question.strip() or question
        queries = plan.queries(complete)

        retrieval_started = time.perf_counter()
        retrieved = self._retrieve(retriever, queries)
        retrieval_seconds = time.perf_counter() - retrieval_started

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
                standalone_question=complete,
                search_queries=tuple(queries),
                plan_seconds=plan_seconds,
                plan_cached=plan_cached,
            )

        if not generate:
            return result(None)

        try:
            first, answer_seconds = llm.answer(complete, retrieved, turns)
        except GenerationUnavailableError as outage:
            return result(None, error=plan_error or explain_outage(outage))
        if first.evidence == "found":
            return result(first, answer_seconds)

        # The passages fell short: read the whole document.
        first_status: Literal["partial", "not_found"] = first.evidence
        document, total = self.document_passages(
            " ".join([complete, *queries]), sources, seed=retrieved
        )
        if {c.vector_id for c in document} <= {c.vector_id for c in retrieved}:
            # The passages already were the whole document; reading it again adds nothing.
            return result(first, answer_seconds)
        try:
            second, fallback_seconds = llm.answer(complete, document, turns)
        except GenerationUnavailableError as outage:
            failed = Fallback(len(document), total, 0.0, first_status, error=explain_outage(outage))
            return result(first, answer_seconds, failed)
        better = _RANK[second.evidence] >= _RANK[first.evidence]
        fallback = Fallback(len(document), total, fallback_seconds, first_status, used=better)
        return result(second if better else first, answer_seconds, fallback)
