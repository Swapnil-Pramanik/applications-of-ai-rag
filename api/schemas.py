"""JSON shapes the API returns, and the functions that build them.

Everything the frontend needs is computed here (paper titles, footnote
numbers, algorithm labels, search costs), so the frontend only draws.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from api.notebook import GuideStatus, SourceInfo
from app.search.algorithms import ALGORITHMS
from ui.service import DemoResult, Status, numbered_claims, paper_title

BENCHMARK_PATH = Path(__file__).resolve().parents[1] / "eval" / "results" / "search-comparison.json"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    algorithm: str = "best_first"
    generate: bool = True
    # Filenames to answer from. Only these sources are searched.
    sources: list[str] = Field(min_length=1)


class Passage(BaseModel):
    rank: int
    title: str
    source_filename: str
    page_number: int
    score: float
    text: str


class Source(BaseModel):
    number: int
    title: str
    source_filename: str
    page_number: int
    quote: str


class ClaimOut(BaseModel):
    text: str
    sources: list[int]


class SearchOut(BaseModel):
    nodes_expanded: int
    max_frontier: int
    total_nodes: int
    ms: float
    goals_found: int | None
    trace: list[str]


class QueryResponse(BaseModel):
    question: str
    algorithm: str
    algorithm_label: str
    family: str
    status: Status
    claims: list[ClaimOut]
    sources: list[Source]
    missing: str | None
    general_answer: str | None
    error: str | None
    search: SearchOut
    passages: list[Passage]
    seconds: float


def to_response(result: DemoResult, total_nodes: int) -> QueryResponse:
    answer = result.answer
    label, family = ALGORITHMS[result.algorithm]
    search = result.search
    return QueryResponse(
        question=result.question,
        algorithm=result.algorithm,
        algorithm_label=label,
        family=family,
        status=result.status,
        claims=[
            ClaimOut(text=claim.text, sources=numbers)
            for claim, numbers in (numbered_claims(answer) if answer else [])
        ],
        sources=[
            Source(
                number=n,
                title=paper_title(c.source_filename),
                source_filename=c.source_filename,
                page_number=c.page_number,
                quote=c.quote,
            )
            for n, c in enumerate(answer.citations if answer else (), start=1)
        ],
        missing=(answer.missing or None) if answer else None,
        general_answer=(answer.general_answer or None) if answer else None,
        error=result.error,
        search=SearchOut(
            nodes_expanded=search.nodes_expanded,
            max_frontier=search.max_frontier,
            total_nodes=total_nodes,
            ms=round(search.seconds * 1000, 2),
            goals_found=search.goals_found,
            trace=list(search.trace),
        ),
        passages=[
            Passage(
                rank=rank,
                title=paper_title(chunk.source_filename),
                source_filename=chunk.source_filename,
                page_number=chunk.page_number,
                score=round(chunk.score, 4),
                text=chunk.text,
            )
            for rank, chunk in enumerate(result.retrieved, start=1)
        ],
        seconds=round(result.seconds, 3),
    )


class AlgorithmOut(BaseModel):
    key: str
    label: str
    family: str


class BenchmarkRow(BaseModel):
    setting: str
    algorithm: str
    found: int
    n: int
    mean_expanded: float
    mean_frontier: float
    median_ms: float


class MetaResponse(BaseModel):
    llm: str
    algorithms: list[AlgorithmOut]
    max_upload_mb: int
    # From `make eval-search`; empty until it has been run.
    benchmark: list[BenchmarkRow]


def load_benchmark(path: Path = BENCHMARK_PATH) -> list[BenchmarkRow]:
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [BenchmarkRow.model_validate(row) for row in rows]


class CaseStudyOut(BaseModel):
    kind: str
    label: str
    question: str
    expect: str


class SourceOut(BaseModel):
    filename: str
    chunks: int
    guide_status: GuideStatus
    guide_error: str | None
    summary: str | None
    case_studies: list[CaseStudyOut]
    ocr_pages: int


def source_out(info: SourceInfo) -> SourceOut:
    return SourceOut(
        filename=info.filename,
        chunks=info.chunks,
        ocr_pages=info.ocr_pages,
        guide_status=info.guide.status,
        guide_error=info.guide.error,
        summary=info.guide.guide.summary if info.guide.guide else None,
        case_studies=[
            CaseStudyOut(kind=c.kind, label=c.label, question=c.question, expect=c.expect)
            for c in info.case_studies
        ],
    )
