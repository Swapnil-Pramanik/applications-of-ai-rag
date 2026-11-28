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
from app.generation.schema import ModelAnswer
from eval.harness.corpus_index import EvalCorpus
from tests.unit.test_guide import GUIDE
from tests.unit.test_ocr import needs_tesseract, text_page
from tests.unit.test_ui_service import StubClient, ones_embedder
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
    demo = DemoService(EvalCorpus.empty(), client=client or StubClient(), embedder=ones_embedder())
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
    assert [a["key"] for a in meta["algorithms"]] == [
        "bfs",
        "dfs",
        "best_first",
        "beam",
        "hill_climbing",
    ]
    assert {a["family"] for a in meta["algorithms"]} == {"uninformed", "informed", "local"}
    assert isinstance(meta["benchmark"], list)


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
    data = ask(client, "zebrafish", algorithm="bfs")
    assert data["status"] == "found"
    assert {p["source_filename"] for p in data["passages"]} == {"notes.txt"}  # type: ignore[attr-defined]
    assert data["sources"][0]["title"] == "notes.txt"  # type: ignore[index]


def test_search_costs_are_reported(client: TestClient) -> None:
    add(client)
    bfs = ask(client, "zebrafish optimizer", algorithm="bfs", generate=False)
    best = ask(client, "zebrafish optimizer", algorithm="best_first", generate=False)
    for data in (bfs, best):
        search = data["search"]
        assert search["nodes_expanded"] > 0 and search["total_nodes"] > 0  # type: ignore[index]
        assert search["trace"][0] == "Notebook"  # type: ignore[index]
    assert bfs["family"] == "uninformed" and bfs["search"]["goals_found"] is not None  # type: ignore[index]
    assert best["family"] == "informed" and best["search"]["goals_found"] is None  # type: ignore[index]


def test_not_found_search_only_and_outage() -> None:
    not_found = StubClient(
        ModelAnswer(evidence="not_found", missing="Not in the file.", general_answer="Paris.")
    )
    with TestClient(create_app(notebook(client=not_found))) as c:
        add(c)
        data = ask(c, OFF_TOPIC_QUESTION)
        assert data["status"] == "not_found" and data["general_answer"] == "Paris."
        assert data["missing"] == "Not in the file." and data["passages"]
    with TestClient(create_app(notebook())) as c:
        add(c)
        data = ask(c, "zebrafish", algorithm="dfs", generate=False)
        assert data["status"] == "search_only" and data["claims"] == []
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
    bad = {"question": "x", "algorithm": "nope", "sources": ["notes.txt"]}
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
