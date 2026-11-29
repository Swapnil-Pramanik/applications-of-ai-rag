"""The notebook HTTP API, with stub models, LLM and guide writer."""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.notebook import OFF_TOPIC_QUESTION, NotebookService
from app.generation.gemini import GenerationUnavailableError
from app.generation.guide import SourceGuide
from eval.harness.corpus_index import EvalCorpus
from tests.unit.test_guide import GUIDE
from tests.unit.test_ocr import needs_tesseract, text_page
from tests.unit.test_ui_service import FOUND, NOT_FOUND, FixedReranker, StubClient, ones_embedder
from ui.service import DemoService

# Several chunks, with "zebrafish" in only one.
FILLER = "".join(
    f"Paragraph {i} discusses unrelated topic number {i} at length. " * 6 + "\n\n" for i in range(6)
)
NOTES = (
    "notes.txt",
    (FILLER + "The zebrafish optimizer uses a learning rate of 0.42.").encode(),
    "text/plain",
)


class StubGuides:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.texts: list[str] = []

    def generate_guide(self, text: str) -> SourceGuide:
        self.texts.append(text)
        if self.error is not None:
            raise self.error
        return GUIDE


def notebook(client: StubClient | None = None, guides: StubGuides | None = None) -> NotebookService:
    demo = DemoService(
        EvalCorpus.empty(),
        client=client or StubClient(),
        embedder=ones_embedder(),
        reranker=FixedReranker(),
    )
    return NotebookService(demo, guide_client=guides or StubGuides(), runner=lambda job: job())


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(notebook())) as c:
        yield c


def add(c: TestClient, file: tuple[str, bytes, str] = NOTES) -> dict[str, object]:
    response = c.post("/api/sources", files={"file": file})
    assert response.status_code == 200, response.text
    body: dict[str, object] = response.json()
    return body


def ask(c: TestClient, question: str, **extra: object) -> dict[str, object]:
    body = {"question": question, "sources": ["notes.txt"], **extra}
    response = c.post("/api/query", json=body)
    assert response.status_code == 200, response.text
    data: dict[str, object] = response.json()
    return data


def test_the_notebook_starts_empty(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok", "sources": 0, "chunks": 0}
    assert client.get("/api/sources").json() == []
    meta = client.get("/api/meta").json()
    assert [s["key"] for s in meta["strategies"]] == ["sparse", "dense", "hybrid+rerank"]
    assert [s["family"] for s in meta["strategies"]] == ["uninformed", "informed", "reranked"]
    assert meta["default_strategy"] == "hybrid+rerank"
    # The committed ablation results feed the benchmark table.
    assert {r["strategy"] for r in meta["benchmark"]} == {"sparse", "dense", "hybrid+rerank"}


def test_asking_before_adding_a_source_is_rejected(client: TestClient) -> None:
    r = client.post("/api/query", json={"question": "anything", "sources": ["notes.txt"]})
    assert r.status_code == 422 and "no sources" in r.json()["detail"]
    assert client.post("/api/query", json={"question": "x", "sources": []}).status_code == 422


def test_an_added_source_gets_a_guide_with_five_case_studies(client: TestClient) -> None:
    source = add(client)
    assert source["filename"] == "notes.txt" and source["guide_status"] == "ready"
    assert source["summary"] == GUIDE.summary
    cases = {c["kind"]: c["question"] for c in source["case_studies"]}  # type: ignore[attr-defined]
    assert cases == {
        "fact": GUIDE.fact_question,
        "comparison": GUIDE.comparison_question,
        "multi_hop": GUIDE.multi_hop_question,
        "off_topic": OFF_TOPIC_QUESTION,
        "not_in_document": GUIDE.not_in_document_question,
    }
    assert client.get("/api/sources").json() == [source]


def test_a_failed_guide_still_leaves_the_source_usable() -> None:
    guides = StubGuides(error=GenerationUnavailableError("busy", status_code=503))
    with TestClient(create_app(notebook(guides=guides))) as c:
        source = add(c)
        assert source["guide_status"] == "failed" and "busy" in str(source["guide_error"])
        assert [x["kind"] for x in source["case_studies"]] == ["off_topic"]  # type: ignore[attr-defined]
        assert ask(c, "zebrafish")["status"] == "found"
    assert "zebrafish" in guides.texts[0]


def test_answers_come_only_from_the_selected_source(client: TestClient) -> None:
    add(client)
    add(client, ("other.md", (FILLER + "Zebrafish bananas are yellow.").encode(), "text/markdown"))
    data = ask(client, "zebrafish", strategy="sparse")
    assert data["status"] == "found"
    assert {p["source_filename"] for p in data["passages"]} == {"notes.txt"}  # type: ignore[attr-defined]
    assert data["sources"][0]["title"] == "notes.txt"  # type: ignore[index]
    # Each claim says how to lay it out (paragraph, bullet, numbered, table, chart or heading).
    assert data["claims"][0]["kind"] == "paragraph"  # type: ignore[index]
    assert data["claims"][0]["chart_type"] is None  # type: ignore[index]


def test_step_timings_are_reported(client: TestClient) -> None:
    add(client)
    data = ask(client, "zebrafish optimizer", strategy="dense")
    assert data["strategy_label"] == "Semantic search (embeddings)"
    assert data["family"] == "informed" and data["family_label"] == "Informed"
    assert data["answered_from"] == "passages" and data["fallback"] is None
    assert data["retrieval_seconds"] >= 0 and data["answer_seconds"] >= 0
    assert data["seconds"] >= data["retrieval_seconds"]


def test_whole_document_fallback_retrieval_only_and_outage() -> None:
    with TestClient(create_app(notebook(client=StubClient(NOT_FOUND, FOUND)))) as c:
        add(c)
        data = ask(c, "zebrafish", strategy="sparse")
        assert data["status"] == "found" and data["answered_from"] == "document"
        fallback = data["fallback"]
        assert fallback["used"] and fallback["first_status"] == "not_found"  # type: ignore[index]
        assert fallback["passages_read"] == fallback["total_passages"]  # type: ignore[index]
    with TestClient(create_app(notebook(client=StubClient(NOT_FOUND)))) as c:
        add(c)
        data = ask(c, OFF_TOPIC_QUESTION)
        assert data["status"] == "not_found" and data["missing"]
    with TestClient(create_app(notebook())) as c:
        add(c)
        data = ask(c, "zebrafish", generate=False)
        assert data["status"] == "retrieval_only" and data["claims"] == []
    outage = StubClient(error=GenerationUnavailableError("busy", status_code=503))
    with TestClient(create_app(notebook(client=outage))) as c:
        add(c)
        data = ask(c, "zebrafish")
        assert data["status"] == "error" and "503" in str(data["error"]) and data["passages"]


def test_removing_a_source(client: TestClient) -> None:
    add(client)
    assert client.delete("/api/sources/notes.txt").status_code == 204
    assert client.get("/api/sources").json() == []
    assert client.delete("/api/sources/notes.txt").status_code == 404


def test_bad_uploads_and_queries_are_rejected(client: TestClient) -> None:
    assert client.post("/api/sources", files={"file": ("x.exe", b"MZ", "a/b")}).status_code == 415
    add(client)
    dup = client.post("/api/sources", files={"file": NOTES})
    assert dup.status_code == 422 and "already" in dup.json()["detail"]
    broken = client.post("/api/sources", files={"file": ("b.pdf", b"not a pdf", "application/pdf")})
    assert broken.status_code == 422
    bad = {"question": "x", "strategy": "bfs", "sources": ["notes.txt"]}
    assert client.post("/api/query", json=bad).status_code == 422
    blank = {"question": "   ", "sources": ["notes.txt"]}
    assert client.post("/api/query", json=blank).status_code == 422


def test_a_client_supplied_path_is_reduced_to_its_filename(client: TestClient) -> None:
    source = add(client, ("../../evil.txt", b"zebrafish", "text/plain"))
    assert source["filename"] == "evil.txt"


@needs_tesseract
def test_a_photo_of_a_page_is_read_by_ocr(client: TestClient) -> None:
    ok, png = cv2.imencode(".png", text_page())
    assert ok
    source = add(client, ("page.png", png.tobytes(), "image/png"))
    assert source["ocr_pages"] == 1 and source["chunks"] >= 1
    assert add(client)["ocr_pages"] == 0  # a text file is not OCR'd
    assert source["figures"] == 0  # no vision reader in tests


def test_the_conversation_is_accepted_and_the_plan_returned(client: TestClient) -> None:
    add(client)
    history = [{"question": "What optimizer?", "answer": "The zebrafish optimizer."}]
    data = ask(client, "and its learning rate?", history=history)
    # With a stub LLM there is no planner, so the question is its own search.
    assert data["standalone_question"] == "and its learning rate?"
    assert data["search_queries"] == ["and its learning rate?"]
    assert data["plan_seconds"] == 0 and data["plan_cached"] is False
    assert data["strategy_seconds"] >= data["retrieval_seconds"]
    too_long = {"question": "x", "sources": ["notes.txt"], "history": [history[0]] * 21}
    assert client.post("/api/query", json=too_long).status_code == 422
