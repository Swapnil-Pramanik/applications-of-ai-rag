"""The search tree and the five algorithms, on small hand-built documents.

Vectors are chosen by hand (2-D, unit length) so the heuristic's preferences
are known in advance, and every expected count can be worked out on paper.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pytest

from app.search.algorithms import (
    ALGORITHMS,
    GOAL_COVERAGE,
    Heuristic,
    beam_search,
    breadth_first,
    depth_first,
    greedy_best_first,
    hill_climbing,
    keyword_share,
    run_search,
)
from app.search.tree import SECTION_PAGES, SearchTree


@dataclass(frozen=True)
class P:
    vector_id: int
    text: str
    page_number: int
    chunk_index: int
    source_filename: str


EAST = [1.0, 0.0]
NORTH = [0.0, 1.0]


def build(rows: list[tuple[str, int, str, list[float]]]) -> SearchTree:
    passages = [P(i, text, page, i, doc) for i, (doc, page, text, _) in enumerate(rows)]
    vectors = np.array([v for *_, v in rows], dtype=np.float32)
    return SearchTree(passages, vectors)


# Two documents. The answer ("zebrafish learning rate") is in b.pdf, page 2.
ROWS = [
    ("a.pdf", 1, "residual networks ease training", NORTH),
    ("a.pdf", 1, "batch normalisation speeds training", NORTH),
    ("a.pdf", 2, "dropout prevents overfitting", NORTH),
    ("b.pdf", 1, "the zebrafish dataset has fish images", NORTH),
    ("b.pdf", 2, "the zebrafish model uses a learning rate of 0.42", EAST),
]
QUESTION = "zebrafish learning rate"


def tree() -> SearchTree:
    return build(ROWS)


def heuristic(t: SearchTree, query: list[float] = EAST) -> Heuristic:
    return Heuristic(t, QUESTION, np.array(query, dtype=np.float32))


# --- the tree --------------------------------------------------------------


def test_the_tree_has_notebook_document_section_page_passage_levels() -> None:
    t = tree()
    kinds = [n.kind for n in t.nodes]
    # root, 2 documents, 1 section each, 2 pages each, 5 passages
    assert kinds.count("notebook") == 1 and kinds.count("document") == 2
    assert kinds.count("section") == 2 and kinds.count("page") == 4
    assert kinds.count("passage") == 5 and len(t) == 14
    assert [t.nodes[c].label for c in t.root.children] == ["a.pdf", "b.pdf"]


def test_pages_are_grouped_into_sections_of_fixed_size() -> None:
    rows = [("a.pdf", page, f"text {page}", EAST) for page in range(1, SECTION_PAGES + 3)]
    t = build(rows)
    sections = [n for n in t.nodes if n.kind == "section"]
    assert len(sections) == 2
    assert len(sections[0].children) == SECTION_PAGES and len(sections[1].children) == 2


def test_a_parent_vector_is_the_normalised_mean_of_its_children() -> None:
    t = build([("a.pdf", 1, "x", EAST), ("a.pdf", 1, "y", NORTH)])
    page = next(n for n in t.nodes if n.kind == "page")
    expected = np.array([1.0, 1.0]) / np.sqrt(2)
    assert np.allclose(t.vectors[page.id], expected, atol=1e-6)


def test_a_parent_knows_every_keyword_beneath_it() -> None:
    t = tree()
    doc_b = t.nodes[t.root.children[1]]
    assert {"zebrafish", "fish", "0.42"} <= t.node_keywords[doc_b.id]
    assert "dropout" not in t.node_keywords[doc_b.id]


def test_keyword_match_weights_rare_words_more() -> None:
    t = tree()
    terms = frozenset({"training", "zebrafish"})  # each in 2 of 5 passages: equal weight
    first_page_a = next(n for n in t.nodes if n.label == "a.pdf p. 1")
    assert t.keyword_match(terms, first_page_a.id) == pytest.approx(0.5)
    rare = frozenset({"dropout", "training"})  # dropout is rarer, so it counts for more
    page_2_a = next(n for n in t.nodes if n.label == "a.pdf p. 2")
    assert t.keyword_match(rare, page_2_a.id) > 0.5


def test_mismatched_passages_and_vectors_are_rejected() -> None:
    with pytest.raises(ValueError):
        SearchTree([P(0, "x", 1, 0, "a.pdf")], np.zeros((2, 2), dtype=np.float32))


# --- uninformed ------------------------------------------------------------


def test_keyword_share() -> None:
    assert keyword_share(frozenset({"a", "b"}), frozenset({"a", "c"})) == 0.5
    assert keyword_share(frozenset(), frozenset({"a"})) == 0.0


def test_bfs_expands_level_by_level_and_stops_at_the_goal() -> None:
    t = tree()
    result = breadth_first(t, QUESTION, k=1)

    assert result.trace[:3] == ("Notebook", "a.pdf", "b.pdf")
    assert result.goals_found == 1
    assert t.passages[result.hits[0][0]].page_number == 2  # the 0.42 passage
    # BFS reaches the goal (the last passage) only after expanding every node.
    assert result.nodes_expanded == len(t)


def test_dfs_goes_down_one_branch_first_and_keeps_a_smaller_frontier() -> None:
    t = tree()
    dfs = depth_first(t, QUESTION, k=1)
    bfs = breadth_first(t, QUESTION, k=1)

    assert dfs.trace[:5] == ("Notebook", "a.pdf", "a.pdf pp. 1-10", "a.pdf p. 1", "a.pdf p. 1 #0")
    assert dfs.hits == bfs.hits
    assert dfs.max_frontier < bfs.max_frontier


def test_uninformed_search_falls_back_to_the_closest_misses_instead_of_nothing() -> None:
    t = tree()
    result = breadth_first(t, "zebrafish swimming speed underwater", k=2)
    assert result.goals_found == 0  # no passage has 60% of those words
    assert len(result.hits) == 2
    assert all(score < GOAL_COVERAGE for _, score in result.hits)
    assert "zebrafish" in t.passages[result.hits[0][0]].text


# --- informed --------------------------------------------------------------


def test_greedy_best_first_goes_straight_to_the_promising_branch() -> None:
    t = tree()
    result = greedy_best_first(t, heuristic(t), k=1)

    assert t.passages[result.hits[0][0]].page_number == 2
    assert result.trace == ("Notebook", "b.pdf", "b.pdf pp. 1-10", "b.pdf p. 2", "b.pdf p. 2 #4")
    assert result.nodes_expanded < breadth_first(t, QUESTION, k=1).nodes_expanded


def test_the_heuristic_is_only_computed_for_nodes_the_search_reaches() -> None:
    t = tree()
    h = heuristic(t)
    greedy_best_first(t, h, k=1)
    assert h.evaluated < len(t)


def test_beam_search_keeps_only_the_best_nodes_per_level() -> None:
    t = tree()
    result = beam_search(t, heuristic(t), k=1, width=1)
    assert t.passages[result.hits[0][0]].source_filename == "b.pdf"
    assert result.trace[:2] == ("Notebook", "b.pdf")


def test_a_narrow_beam_can_prune_away_the_answer() -> None:
    """Beam search is incomplete: a misleading parent hides a good child."""
    rows = [
        ("a.pdf", 1, "decoy", [0.8, 0.6]),
        ("a.pdf", 1, "decoy", [0.8, 0.6]),
        ("b.pdf", 1, "unrelated", NORTH),
        ("b.pdf", 1, "the answer", EAST),
    ]
    t = build(rows)
    query = np.array(EAST, dtype=np.float32)
    # No keywords in the question, so only the meaning half of the heuristic speaks.
    beam = beam_search(t, Heuristic(t, "", query), k=1, width=1)
    best = greedy_best_first(t, Heuristic(t, "", query), k=4)
    assert t.passages[beam.hits[0][0]].text == "decoy"
    assert "the answer" in {t.passages[i].text for i, _ in best.hits}


# --- local -----------------------------------------------------------------


def test_hill_climbing_stops_at_a_local_maximum() -> None:
    # Promise along the line rises to a small peak at 1, dips, then the global peak at 4.
    rows = [
        ("a.pdf", 1, "x", [0.6, 0.8]),
        ("a.pdf", 1, "x", [0.8, 0.6]),
        ("a.pdf", 1, "x", [0.0, 1.0]),
        ("a.pdf", 1, "x", [0.6, 0.8]),
        ("a.pdf", 1, "x", [1.0, 0.0]),
    ]
    t = build(rows)
    h = Heuristic(t, "", np.array(EAST, dtype=np.float32))
    seed = next(s for s in range(100) if random.Random(s).randrange(5) == 0)
    result = hill_climbing(t, h, k=1, restarts=1, seed=seed)
    assert result.hits[0][0] == 1  # stuck on the local peak, not passage 4
    assert result.max_frontier == 1


def test_hill_climbing_does_not_walk_across_documents() -> None:
    rows = [("a.pdf", 1, "x", NORTH), ("b.pdf", 1, "x", EAST)]
    t = build(rows)
    h = Heuristic(t, "", np.array(EAST, dtype=np.float32))
    seed = next(s for s in range(100) if random.Random(s).randrange(2) == 0)
    result = hill_climbing(t, h, k=2, restarts=1, seed=seed)
    assert [i for i, _ in result.hits] == [0]


# --- run_search ------------------------------------------------------------


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_run_search_times_every_algorithm(algorithm: str) -> None:
    t = tree()
    calls: list[str] = []

    def embed(text: str) -> np.ndarray:
        calls.append(text)
        return np.array(EAST, dtype=np.float32)

    result = run_search(algorithm, t, QUESTION, 2, embed)
    assert result.algorithm == algorithm and result.seconds > 0
    assert 1 <= len(result.hits) <= 2
    # Only the algorithms with a heuristic embed the question.
    assert bool(calls) == (ALGORITHMS[algorithm][1] != "uninformed")


def test_run_search_rejects_an_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="unknown algorithm"):
        run_search("a_star", tree(), QUESTION, 1, lambda _: np.zeros(2))
