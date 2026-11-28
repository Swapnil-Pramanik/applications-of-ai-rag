"""The algorithm-comparison harness, on a tiny two-paper corpus (no models)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from api.schemas import load_benchmark
from app.ingestion.pipeline import EmbeddedChunk
from app.search.algorithms import ALGORITHMS
from eval.harness.corpus_index import EvalCorpus
from eval.harness.golden_set import GoldenQuestion, SupportingSpan
from eval.harness.search_compare import compare, to_markdown

TEXTS = [
    ("a.pdf", "adam uses beta2 of 0.999 by default"),
    ("a.pdf", "residual blocks ease optimisation"),
    ("b.pdf", "the transformer used beta2 of 0.98"),
]


def corpus() -> EvalCorpus:
    chunks = [
        EmbeddedChunk(vector_id=i, chunk_index=i, page_number=1, text=t, source_filename=f)
        for i, (f, t) in enumerate(TEXTS)
    ]
    return EvalCorpus(chunks, np.eye(3, 4, dtype="float32"), 600, 90)


QUESTION = GoldenQuestion(
    id="g1",
    question="adam beta2 default",
    answer="0.999",
    type="numeric",
    relevance="any",
    supporting_spans=(SupportingSpan("a.pdf", 1, "beta2 of 0.999"),),
    verified=True,
)


def test_every_algorithm_is_scored_in_both_settings() -> None:
    rows = compare(corpus(), [QUESTION], lambda _q: np.array([1, 0, 0, 0], dtype="float32"))

    assert {(r.setting, r.algorithm) for r in rows} == {
        (s, a) for s in ("one document", "all 18 documents") for a in ALGORITHMS
    }
    bfs = next(r for r in rows if r.algorithm == "bfs" and r.setting == "one document")
    assert bfs.found == 1 and bfs.n == 1 and bfs.by_type == {"numeric": (1, 1)}

    markdown = to_markdown(rows, {"one document": "x", "all 18 documents": "y"})
    assert "| Breadth-first search | uninformed | 1/1 (100%)" in markdown
    assert "Found, by question type" in markdown


def test_the_api_reads_the_benchmark_file(tmp_path: Path) -> None:
    assert load_benchmark(tmp_path / "missing.json") == []
    rows = compare(corpus(), [QUESTION], lambda _q: np.array([1, 0, 0, 0], dtype="float32"))
    path = tmp_path / "search.json"
    path.write_text(json.dumps([r.__dict__ for r in rows]), encoding="utf-8")
    loaded = load_benchmark(path)
    assert len(loaded) == len(rows) and loaded[0].algorithm == "bfs"
