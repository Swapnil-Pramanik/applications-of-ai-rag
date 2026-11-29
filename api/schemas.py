"""JSON shapes the API returns, and the functions that build them.

Everything the frontend needs is computed here (paper titles, footnote
numbers, strategy labels, step timings), so the frontend only draws.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from api.notebook import GuideStatus, SourceInfo
from ui.service import (
    DEFAULT_STRATEGY,
    STRATEGIES,
    STRATEGY_BY_KEY,
    DemoResult,
    Status,
    numbered_claims,
    paper_title,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "eval" / "results"


class ExchangeIn(BaseModel):
    question: str = Field(max_length=1000)
    answer: str = Field(max_length=4000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    strategy: str = DEFAULT_STRATEGY
    generate: bool = True
    # Filenames to answer from. Only these sources are searched.
    sources: list[str] = Field(min_length=1)
    # Earlier turns of this conversation, oldest first (the service uses the last few).
    history: list[ExchangeIn] = Field(default_factory=list, max_length=20)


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
    # How to lay the block out: consecutive bullet/numbered blocks form one list.
    kind: Literal["paragraph", "heading", "bullet", "numbered", "table", "chart"] = "paragraph"
    text: str
    sources: list[int]
    # For kind "chart": how to draw the table in `text`.
    chart_type: Literal["bar", "line", "pie"] | None = None


class CalculationOut(BaseModel):
    name: str
    expression: str
    value: str  # formatted; "?" when the expression could not be evaluated


class FallbackOut(BaseModel):
    first_status: str
    passages_read: int
    total_passages: int
    truncated: bool
    seconds: float
    used: bool
    error: str | None


class QueryResponse(BaseModel):
    question: str
    strategy: str
    strategy_label: str
    family: str
    family_label: str
    status: Status
    answered_from: str | None  # "passages" | "document"
    claims: list[ClaimOut]
    sources: list[Source]
    missing: str | None
    # The calculator's working: each computed number with its expression.
    calculations: list[CalculationOut]
    error: str | None
    retrieval_seconds: float
    answer_seconds: float
    fallback: FallbackOut | None
    passages: list[Passage]
    seconds: float
    # Time spent waiting out the LLM's rate limit; not included in `seconds`.
    waited_seconds: float
    # Query planning: the complete question and the searches the strategy ran.
    standalone_question: str
    search_queries: list[str]
    plan_seconds: float
    plan_cached: bool
    # Retrieval + answer + whole-document read: the part that depends on the strategy.
    strategy_seconds: float


def to_response(result: DemoResult) -> QueryResponse:
    answer = result.answer
    strategy = STRATEGY_BY_KEY[result.strategy]
    fallback = result.fallback
    return QueryResponse(
        question=result.question,
        strategy=strategy.key,
        strategy_label=strategy.label,
        family=strategy.family,
        family_label=strategy.family_label,
        status=result.status,
        answered_from=result.answered_from,
        claims=[
            ClaimOut(kind=claim.kind, text=claim.text, sources=numbers, chart_type=claim.chart_type)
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
        calculations=[
            CalculationOut(name=c.name, expression=c.expression, value=c.shown)
            for c in (answer.calculations if answer else ())
        ],
        error=result.error,
        retrieval_seconds=round(result.retrieval_seconds, 3),
        answer_seconds=round(result.answer_seconds, 3),
        fallback=(
            FallbackOut(
                first_status=fallback.first_status,
                passages_read=fallback.passages_read,
                total_passages=fallback.total_passages,
                truncated=fallback.truncated,
                seconds=round(fallback.seconds, 3),
                used=fallback.used,
                error=fallback.error,
            )
            if fallback
            else None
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
        waited_seconds=round(result.waited_seconds, 1),
        standalone_question=result.standalone_question,
        search_queries=list(result.search_queries),
        plan_seconds=round(result.plan_seconds, 3),
        plan_cached=result.plan_cached,
        strategy_seconds=round(result.strategy_seconds, 3),
    )


class StrategyOut(BaseModel):
    key: str
    label: str
    family: str
    family_label: str
    blurb: str


class BenchmarkRow(BaseModel):
    strategy: str
    recall_at_5: float
    mrr_at_10: float
    n_questions: int


class MetaResponse(BaseModel):
    llm: str
    strategies: list[StrategyOut]
    default_strategy: str
    max_upload_mb: int
    fallback_max_chars: int
    # Retrieval quality on the 60-question benchmark (from `make eval-ablation`).
    benchmark: list[BenchmarkRow]


def load_benchmark(results_dir: Path = RESULTS_DIR) -> list[BenchmarkRow]:
    """Recall@5 and MRR@10 for each app strategy, from the committed ablation results."""
    rows = []
    for strategy in STRATEGIES:
        path = results_dir / f"retrieval-{strategy.key.replace('+', '-')}-cs600-co90.json"
        if not path.exists():
            continue
        scores = json.loads(path.read_text(encoding="utf-8"))["scores"]
        rows.append(
            BenchmarkRow(
                strategy=strategy.key,
                recall_at_5=scores["recall_at_k"]["5"],
                mrr_at_10=scores["mrr_at_k"]["10"],
                n_questions=scores["n_questions"],
            )
        )
    return rows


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
    figures: int = 0  # charts and diagrams read by the vision model


def source_out(info: SourceInfo) -> SourceOut:
    return SourceOut(
        filename=info.filename,
        chunks=info.chunks,
        ocr_pages=info.ocr_pages,
        figures=info.figures,
        guide_status=info.guide.status,
        guide_error=info.guide.error,
        summary=info.guide.guide.summary if info.guide.guide else None,
        case_studies=[
            CaseStudyOut(kind=c.kind, label=c.label, question=c.question, expect=c.expect)
            for c in info.case_studies
        ],
    )
