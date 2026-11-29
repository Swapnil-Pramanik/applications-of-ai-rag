"""FastAPI app for the notebook UI: `make api` serves it on http://localhost:8000 (docs at /docs).

NotebookLM-style: the notebook starts empty, you add sources, and every
question searches only the sources you select, with the retrieval strategy
you pick. Each route is a thin wrapper over `NotebookService`, which wraps
`DemoService`. Deliberately no auth, database, rate limiting or streaming:
this is a local demo backend, and state lives in memory until restart.
"""

from __future__ import annotations

import tempfile
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.notebook import NotebookService
from api.schemas import (
    MetaResponse,
    QueryRequest,
    QueryResponse,
    SourceOut,
    StrategyOut,
    load_benchmark,
    source_out,
    to_response,
)
from app.core.config import settings
from app.generation.llm import llm_label
from app.generation.schema import Exchange
from app.generation.vision import VisionFigureReader
from app.ingestion.parsers import UnsupportedFormatError
from eval.harness.corpus_index import EvalCorpus
from ui.service import (
    DEFAULT_STRATEGY,
    STRATEGIES,
    STRATEGY_BY_KEY,
    DemoService,
    NoSourcesError,
    UploadError,
)

MAX_UPLOAD_MB = 20


class UploadProgressOut(BaseModel):
    stage: str  # receiving | reading | ocr | figures | loading_models | indexing | finishing
    done: int
    total: int


class UploadTracker:
    """Progress of uploads in flight, keyed by an id the browser chooses.

    The browser polls `GET /api/uploads/{id}` while its `POST /api/sources`
    runs, to draw a real progress bar for the slow part (reading pages,
    indexing passages). Entries are removed when the upload finishes.
    """

    def __init__(self) -> None:
        self._state: dict[str, UploadProgressOut] = {}
        self._lock = threading.Lock()

    def update(self, upload_id: str, stage: str, done: int, total: int) -> None:
        with self._lock:
            self._state[upload_id] = UploadProgressOut(stage=stage, done=done, total=total)

    def get(self, upload_id: str) -> UploadProgressOut | None:
        with self._lock:
            return self._state.get(upload_id)

    def finish(self, upload_id: str) -> None:
        with self._lock:
            self._state.pop(upload_id, None)


ALLOWED_SUFFIXES = (".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg")


def empty_notebook() -> NotebookService:
    # Charts and diagrams are read by the vision model on Groq when it is configured.
    reader = (
        VisionFigureReader()
        if settings.figure_reading and settings.llm_provider == "groq" and settings.groq_api_key
        else None
    )
    return NotebookService(DemoService(EvalCorpus.empty()), figure_reader=reader)


def get_notebook(request: Request) -> NotebookService:
    notebook: NotebookService = request.app.state.notebook
    return notebook


Notebook = Annotated[NotebookService, Depends(get_notebook)]


def create_app(notebook: NotebookService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.notebook = notebook if notebook is not None else empty_notebook()
        app.state.uploads = UploadTracker()
        yield

    app = FastAPI(title="Notebook API", version="2.0", lifespan=lifespan)
    # The browser calls the API directly from the Next.js dev server.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health(nb: Notebook) -> dict[str, object]:
        return {"status": "ok", "sources": len(nb.sources()), "chunks": nb.chunk_count}

    @app.get("/api/meta", response_model=MetaResponse)
    def meta() -> MetaResponse:
        return MetaResponse(
            llm=llm_label(),
            strategies=[
                StrategyOut(
                    key=s.key,
                    label=s.label,
                    family=s.family,
                    family_label=s.family_label,
                    blurb=s.blurb,
                )
                for s in STRATEGIES
            ],
            default_strategy=DEFAULT_STRATEGY,
            max_upload_mb=MAX_UPLOAD_MB,
            fallback_max_chars=settings.fallback_max_chars,
            benchmark=load_benchmark(),
        )

    @app.get("/api/sources", response_model=list[SourceOut])
    def list_sources(nb: Notebook) -> list[SourceOut]:
        return [source_out(s) for s in nb.sources()]

    @app.get("/api/uploads/{upload_id}", response_model=UploadProgressOut)
    def upload_progress(upload_id: str, request: Request) -> UploadProgressOut:
        progress = request.app.state.uploads.get(upload_id)
        if progress is None:
            raise HTTPException(404, "no upload in progress with that id")
        result: UploadProgressOut = progress
        return result

    @app.post("/api/sources", response_model=SourceOut)
    async def add_source(
        file: UploadFile,
        nb: Notebook,
        request: Request,
        upload_id: Annotated[str | None, Query(max_length=64)] = None,
    ) -> SourceOut:
        # Path(...).name drops any directory part a client sends in the filename.
        name = Path(file.filename or "").name
        if not name.lower().endswith(ALLOWED_SUFFIXES):
            raise HTTPException(415, f"supported file types: {', '.join(ALLOWED_SUFFIXES)}")
        data = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"file is larger than {MAX_UPLOAD_MB} MB")

        tracker: UploadTracker = request.app.state.uploads
        progress = (
            (lambda stage, done, total: tracker.update(upload_id, stage, done, total))
            if upload_id
            else None
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(data)
            if progress:
                progress("receiving", 1, 1)
            try:
                # Parsing and embedding are CPU-bound; keep them off the event loop.
                await run_in_threadpool(nb.add_source, path, progress)
            except (UploadError, UnsupportedFormatError) as error:
                raise HTTPException(422, str(error)) from error
            except Exception as error:  # a corrupt PDF raises from deep inside PyMuPDF
                raise HTTPException(422, f"could not read {name}: {error}") from error
            finally:
                if upload_id:
                    tracker.finish(upload_id)
        return next(source_out(s) for s in nb.sources() if s.filename == name)

    @app.delete("/api/sources/{filename}", status_code=204)
    def remove_source(filename: str, nb: Notebook) -> None:
        try:
            nb.remove_source(filename)
        except KeyError as error:
            raise HTTPException(404, f"no source named {filename!r}") from error

    @app.post("/api/query", response_model=QueryResponse)
    def query(body: QueryRequest, nb: Notebook) -> QueryResponse:
        if body.strategy not in STRATEGY_BY_KEY:
            raise HTTPException(422, f"unknown strategy {body.strategy!r}")
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "question is empty")
        try:
            history = [Exchange(question=t.question, answer=t.answer) for t in body.history]
            result = nb.ask(
                question,
                body.strategy,
                generate=body.generate,
                sources=body.sources,
                history=history,
            )
        except NoSourcesError as error:
            raise HTTPException(422, str(error)) from error
        return to_response(result)

    return app


app = create_app()
