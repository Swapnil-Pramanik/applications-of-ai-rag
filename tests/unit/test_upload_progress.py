"""Upload progress: indexing in batches, the API tracker and the progress endpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.main import UploadTracker, create_app
from app.core.config import settings
from app.ingestion.embedder import Embedder
from app.ingestion.pipeline import EMBED_PROGRESS_BATCH, ingest_document
from tests.unit.test_api import NOTES, add, notebook


class CountingModel:
    def __init__(self) -> None:
        self.batches: list[int] = []

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        self.batches.append(len(texts))
        return np.ones((len(texts), settings.embedding_dim), dtype=np.float32)


def test_indexing_reports_progress_in_batches(tmp_path: Path) -> None:
    doc = tmp_path / "long.txt"
    doc.write_text("\n\n".join(f"Paragraph {i}. " * 40 for i in range(40)), encoding="utf-8")
    model = CountingModel()
    events: list[tuple[str, int, int]] = []
    result = ingest_document(
        doc,
        embedder=Embedder(model=model),
        progress=lambda *e: events.append(e),  # type: ignore[arg-type]
    )

    total = len(result.chunks)
    assert total > EMBED_PROGRESS_BATCH
    indexing = [e for e in events if e[0] == "indexing"]
    assert indexing[0] == ("indexing", 0, total) and indexing[-1] == ("indexing", total, total)
    assert max(model.batches) <= EMBED_PROGRESS_BATCH
    assert len(result.vectors) == total
    # The model was already loaded, so no "loading" stage was reported.
    assert all(stage != "loading_models" for stage, *_ in events)


def test_a_cold_embedder_reports_model_loading(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    doc = tmp_path / "short.txt"
    doc.write_text("one short passage", encoding="utf-8")
    embedder = Embedder()
    monkeypatch.setattr("app.ingestion.embedder._load_model", lambda name: CountingModel())
    events: list[tuple[str, int, int]] = []
    ingest_document(doc, embedder=embedder, progress=lambda *e: events.append(e))
    assert events[0] == ("loading_models", 0, 1)


def test_the_tracker_keeps_the_latest_stage_until_finished() -> None:
    tracker = UploadTracker()
    tracker.update("a", "reading", 1, 10)
    tracker.update("a", "reading", 2, 10)
    progress = tracker.get("a")
    assert progress is not None and (progress.stage, progress.done, progress.total) == (
        "reading",
        2,
        10,
    )
    tracker.finish("a")
    assert tracker.get("a") is None


def test_an_upload_with_an_id_is_tracked_then_cleared() -> None:
    nb = notebook()
    seen: list[tuple[str, int, int]] = []
    original = nb.add_source

    def recording_add(path: Path, progress=None):  # type: ignore[no-untyped-def]
        def spy(stage: str, done: int, total: int) -> None:
            seen.append((stage, done, total))
            assert progress is not None
            progress(stage, done, total)

        return original(path, spy)

    nb.add_source = recording_add  # type: ignore[method-assign]
    with TestClient(create_app(nb)) as c:
        response = c.post("/api/sources", params={"upload_id": "u1"}, files={"file": NOTES})
        assert response.status_code == 200
        assert c.get("/api/uploads/u1").status_code == 404  # cleared once finished
        assert c.get("/api/uploads/nope").status_code == 404
    stages = [stage for stage, *_ in seen]
    assert stages[0] == "reading" and "indexing" in stages


def test_an_upload_without_an_id_still_works() -> None:
    with TestClient(create_app(notebook())) as c:
        assert add(c)["filename"] == "notes.txt"
