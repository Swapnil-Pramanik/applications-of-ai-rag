"""The notebook's decision logic: search the selected sources, then answer.

One question goes through two steps:

1. **Search.** The chosen algorithm (BFS, DFS, greedy best-first, beam search
   or hill climbing; see `app/search/algorithms.py`) walks the tree of the
   selected documents and returns its top passages, with its costs (nodes
   expanded, largest frontier, milliseconds).
2. **Answer.** The LLM answers from those passages with citations. When they
   do not answer the question it says so and adds its own best answer,
   labelled as not found in the documents. There is no refusal.

Kept free of FastAPI so it is unit-tested like the rest of the project; the
API only turns its results into JSON.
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
from app.ingestion.embedder import Embedder, get_embedder
from app.ingestion.parsers import PageContent, parse_document
from app.ingestion.pipeline import ingest_document
from app.retrieval.base import RetrievedChunk
from app.search.algorithms import ALGORITHMS, SearchResult, run_search
from app.search.tree import SearchTree
from eval.harness.corpus_index import EvalCorpus

Status = Literal["found", "partial", "not_found", "search_only", "error"]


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
class DemoResult:
    question: str
    algorithm: str
    search: SearchResult
    retrieved: tuple[RetrievedChunk, ...]
    # None when answer writing was switched off, or when the LLM was unavailable.
    answer: Answer | None
    error: str | None
    seconds: float  # search + answer, end to end

    @property
    def status(self) -> Status:
        if self.error is not None:
            return "error"
        if self.answer is None:
            return "search_only"
        return self.answer.evidence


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
        return "The LLM's free-tier quota is used up for now. Showing the search results only."
    if error.status_code == 503:
        return "The LLM is overloaded right now (503). Try again in a minute."
    return f"The LLM could not be reached ({error}). Showing the search results only."


class DemoService:
    def __init__(
        self,
        corpus: EvalCorpus,
        *,
        client: StructuredClient | None = None,
        embedder: Embedder | None = None,
        top_k: int | None = None,
    ):
        self._corpus = corpus
        self._embedder = embedder
        self._uploaded: list[str] = []
        # Guards swapping the corpus on upload against a question being answered
        # at the same moment (the API serves requests on a thread pool).
        self._lock = threading.Lock()
        self._client = client
        self._top_k = top_k if top_k is not None else settings.top_k
        # One tree per selection of sources; None means "every source".
        self._trees: dict[frozenset[str] | None, SearchTree] = {}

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

    def tree(self, sources: Collection[str] | None = None) -> SearchTree:
        """The search tree over `sources` (all when None), built once per selection."""
        selected = frozenset(sources) if sources is not None else None
        with self._lock:
            if selected not in self._trees:
                corpus = self._corpus if selected is None else self._corpus.subset(selected)
                if not corpus.chunks:
                    raise NoSourcesError("no sources selected: add or tick a source first")
                self._trees[selected] = SearchTree(corpus.chunks, corpus.vectors)
            return self._trees[selected]

    def remove_document(self, filename: str) -> None:
        """Drop one source. Raises KeyError if it is not in the corpus."""
        with self._lock:
            if filename not in {c.source_filename for c in self._corpus.chunks}:
                raise KeyError(filename)
            keep = [c.source_filename for c in self._corpus.chunks if c.source_filename != filename]
            self._corpus = self._corpus.subset(keep)
            self._trees.clear()
            if filename in self._uploaded:
                self._uploaded.remove(filename)

    def add_document(self, path: Path, pages: list[PageContent] | None = None) -> UploadResult:
        """Parse, chunk and embed one file and make it searchable.

        In memory only: the upload is gone when the process restarts, and it
        never touches `data/papers/`. Raises `UploadError` for a duplicate
        filename or a file with no text, and the parser's
        `UnsupportedFormatError` for an unknown extension. Pass `pages` if the
        caller already parsed the file.
        """
        known = {chunk.source_filename for chunk in self._corpus.chunks}
        if path.name in known:
            raise UploadError(f"{path.name} is already in the corpus")

        if pages is None:
            pages = parse_document(path, ocr=True)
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

        with self._lock:
            old = self._corpus
            self._corpus = EvalCorpus(
                old.chunks + result.chunks,
                np.vstack([old.vectors, result.vectors]),
                old.chunk_size,
                old.chunk_overlap,
            )
            self._trees.clear()
            self._uploaded.append(path.name)
        ocr_pages = sum(page.ocr for page in pages)
        return UploadResult(filename=path.name, chunks=len(result.chunks), ocr_pages=ocr_pages)

    def ask(
        self,
        question: str,
        algorithm: str,
        *,
        generate: bool = True,
        sources: Collection[str] | None = None,
    ) -> DemoResult:
        """Search `sources` (every source when None) with `algorithm`, then answer.

        Raises `NoSourcesError` when the selection contains no indexed text,
        and `ValueError` for an unknown algorithm.
        """
        if algorithm not in ALGORITHMS:
            raise ValueError(f"unknown algorithm {algorithm!r}")
        started = time.perf_counter()
        tree = self.tree(sources)
        embedder = self._embedder or get_embedder()
        search = run_search(algorithm, tree, question, self._top_k, embedder.embed_query)
        chunks = [
            RetrievedChunk(
                vector_id=tree.passages[i].vector_id,
                text=tree.passages[i].text,
                page_number=tree.passages[i].page_number,
                chunk_index=tree.passages[i].chunk_index,
                source_filename=tree.passages[i].source_filename,
                score=score,
            )
            for i, score in search.hits
        ]

        answer: Answer | None = None
        error: str | None = None
        if generate:
            try:
                answer = generate_answer(question, chunks, client=self._client)
            except GenerationUnavailableError as outage:
                # An outage is not "not found". Say so, and still show the search.
                error = explain_outage(outage)
        return DemoResult(
            question=question,
            algorithm=algorithm,
            search=search,
            retrieved=tuple(chunks),
            answer=answer,
            error=error,
            seconds=time.perf_counter() - started,
        )
