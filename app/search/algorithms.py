"""Five search algorithms over the document tree (see `tree.py`).

- **BFS** (uninformed): first in, first out, level by level. Stops when k
  passages pass the keyword goal test.
- **DFS** (uninformed): last in, first out, one branch to the bottom first.
  Same goal test.
- **Greedy best-first** (informed): always expands the frontier node with the
  lowest h(n). Stops when k passages have been taken off the frontier.
- **Beam search** (informed): keeps only the `BEAM_WIDTH` best nodes per level;
  faster, but can prune away the branch holding the answer.
- **Hill climbing** (local): moves to the better neighbouring passage until no
  neighbour is better (a local maximum), over a few random restarts.

**Heuristic.** h(n) = 1 - promise(n), where

    promise(n) = 0.5 * cos(question, n) + 0.5 * keyword_match(question, n)

`cos` compares meanings (BGE embeddings; a parent's vector is the mean of its
children's). `keyword_match` is the rarity-weighted share of the question's
words that occur anywhere under n. Lower h means "more promising". The two
halves are weighted equally; other weightings were tried on the benchmark and
landed within a question or two of each other.

**Goal test (uninformed).** BFS and DFS have no estimate of where the answer
is, so the only thing they can check is the node in hand: a passage is a goal
when it contains at least `GOAL_COVERAGE` of the question's keywords. If fewer
than k goals exist, the search has expanded the whole tree, and it returns
the closest misses so the answer step still has something to read.

Every algorithm reports the textbook costs:
- `nodes_expanded`: nodes taken off the frontier and examined (time)
- `max_frontier`: the largest the frontier grew (memory)
- `seconds`: wall-clock, including embedding the question for the algorithms
  that use a heuristic (BFS and DFS never embed anything)
"""

from __future__ import annotations

import heapq
import random
import time
import zlib
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from app.retrieval.sparse import tokenize
from app.search.tree import SearchTree

Algorithm = Literal["bfs", "dfs", "best_first", "beam", "hill_climbing"]
Family = Literal["uninformed", "informed", "local"]

ALGORITHMS: dict[str, tuple[str, Family]] = {
    "bfs": ("Breadth-first search", "uninformed"),
    "dfs": ("Depth-first search", "uninformed"),
    "best_first": ("Greedy best-first search", "informed"),
    "beam": ("Beam search", "informed"),
    "hill_climbing": ("Hill climbing", "local"),
}

# Fixed before measuring, not tuned on results.
GOAL_COVERAGE = 0.6
MEANING_WEIGHT = 0.5
BEAM_WIDTH = 3
RESTARTS = 8
TRACE_LENGTH = 12

Embed = Callable[[str], np.ndarray]


@dataclass(frozen=True)
class SearchResult:
    algorithm: str
    # (passage index into tree.passages, score), best first. The score is the
    # keyword share for BFS/DFS and promise(n) for the others.
    hits: tuple[tuple[int, float], ...]
    nodes_expanded: int
    max_frontier: int
    seconds: float = 0.0
    # BFS/DFS only: how many passages passed the goal test. Below k means the
    # remaining hits are the closest misses.
    goals_found: int | None = None
    # The first nodes expanded, in order, so the UI can show how the search moved.
    trace: tuple[str, ...] = ()


def keyword_share(question_terms: frozenset[str], passage_terms: frozenset[str]) -> float:
    """Plain (unweighted) share of the question's keywords in a passage."""
    if not question_terms:
        return 0.0
    return len(question_terms & passage_terms) / len(question_terms)


class Heuristic:
    """promise(n) for one question, computed only for nodes the search actually reaches."""

    def __init__(self, tree: SearchTree, question: str, query: np.ndarray):
        self._tree = tree
        self._terms = frozenset(tokenize(question))
        self._query = query
        self.evaluated = 0

    def promise(self, node_id: int) -> float:
        self.evaluated += 1
        meaning = float(self._tree.vectors[node_id] @ self._query)
        words = self._tree.keyword_match(self._terms, node_id)
        return MEANING_WEIGHT * meaning + (1 - MEANING_WEIGHT) * words

    def h(self, node_id: int) -> float:
        return 1.0 - self.promise(node_id)


def _uninformed(tree: SearchTree, question: str, k: int, *, lifo: bool) -> SearchResult:
    terms = frozenset(tokenize(question))
    frontier: deque[int] = deque([tree.root.id])
    expanded, max_frontier = 0, 1
    goals: list[tuple[int, float]] = []
    seen: list[tuple[int, float]] = []
    trace: list[str] = []

    while frontier and len(goals) < k:
        node = tree.nodes[frontier.pop() if lifo else frontier.popleft()]
        expanded += 1
        if len(trace) < TRACE_LENGTH:
            trace.append(node.label)
        if node.passage is not None:
            share = keyword_share(terms, tree.keywords[node.passage])
            seen.append((node.passage, share))
            if share >= GOAL_COVERAGE:
                goals.append((node.passage, share))
        # A stack pops the last child first, so push in reverse to keep reading order.
        frontier.extend(reversed(node.children) if lifo else node.children)
        max_frontier = max(max_frontier, len(frontier))

    hits = list(goals)
    if len(hits) < k:
        found = {i for i, _ in goals}
        misses = sorted((s for s in seen if s[0] not in found), key=lambda s: -s[1])
        hits.extend(misses[: k - len(hits)])
    return SearchResult(
        "dfs" if lifo else "bfs",
        tuple(hits),
        expanded,
        max_frontier,
        goals_found=len(goals),
        trace=tuple(trace),
    )


def breadth_first(tree: SearchTree, question: str, k: int) -> SearchResult:
    return _uninformed(tree, question, k, lifo=False)


def depth_first(tree: SearchTree, question: str, k: int) -> SearchResult:
    return _uninformed(tree, question, k, lifo=True)


def greedy_best_first(tree: SearchTree, heuristic: Heuristic, k: int) -> SearchResult:
    root = tree.root.id
    frontier: list[tuple[float, int]] = [(heuristic.h(root), root)]
    expanded, max_frontier = 0, 1
    hits: list[tuple[int, float]] = []
    trace: list[str] = []

    while frontier and len(hits) < k:
        h, node_id = heapq.heappop(frontier)
        node = tree.nodes[node_id]
        expanded += 1
        if len(trace) < TRACE_LENGTH:
            trace.append(node.label)
        if node.passage is not None:
            hits.append((node.passage, 1.0 - h))
        for child in node.children:
            heapq.heappush(frontier, (heuristic.h(child), child))
        max_frontier = max(max_frontier, len(frontier))

    return SearchResult("best_first", tuple(hits), expanded, max_frontier, trace=tuple(trace))


def beam_search(
    tree: SearchTree, heuristic: Heuristic, k: int, *, width: int = BEAM_WIDTH
) -> SearchResult:
    level = [tree.root.id]
    expanded, max_frontier = 0, 1
    trace: list[str] = []

    while True:
        expanded += len(level)
        trace.extend(tree.nodes[i].label for i in level[: max(0, TRACE_LENGTH - len(trace))])
        scored = sorted(
            ((heuristic.h(c), c) for i in level for c in tree.nodes[i].children),
        )
        max_frontier = max(max_frontier, len(scored))
        if not scored:
            return SearchResult("beam", (), expanded, max_frontier, trace=tuple(trace))
        if tree.nodes[scored[0][1]].passage is not None:
            # Passage level: keep the k best instead of the beam width.
            hits = tuple(
                (passage, 1.0 - h)
                for h, c in scored[:k]
                if (passage := tree.nodes[c].passage) is not None
            )
            return SearchResult("beam", hits, expanded, max_frontier, trace=tuple(trace))
        level = [c for _, c in scored[:width]]


def hill_climbing(
    tree: SearchTree, heuristic: Heuristic, k: int, *, restarts: int = RESTARTS, seed: int = 0
) -> SearchResult:
    """Steepest-ascent hill climbing along the passages in reading order.

    A state is one passage; its neighbours are the passages just before and
    after it in the same document. Each restart begins at a random passage and
    climbs until no neighbour is more promising: a local maximum, which is
    usually not the global one.
    """
    line = tree.passage_nodes
    if not line:
        return SearchResult("hill_climbing", (), 0, 0)
    rng = random.Random(seed)
    value: dict[int, float] = {}  # position in `line` -> promise
    trace: list[str] = []

    def promise(pos: int) -> float:
        if pos not in value:
            value[pos] = heuristic.promise(line[pos])
        return value[pos]

    def document(pos: int) -> str:
        passage = tree.nodes[line[pos]].passage
        return tree.passages[passage].source_filename if passage is not None else ""

    for _ in range(restarts):
        pos = rng.randrange(len(line))
        while True:
            current = promise(pos)
            if len(trace) < TRACE_LENGTH:
                trace.append(tree.nodes[line[pos]].label)
            neighbours = [
                n for n in (pos - 1, pos + 1) if 0 <= n < len(line) and document(n) == document(pos)
            ]
            best = max(neighbours, key=promise, default=None)
            if best is None or promise(best) <= current:
                break
            pos = best

    ranked = sorted(value.items(), key=lambda item: -item[1])[:k]
    hits = tuple(
        (passage, score)
        for pos, score in ranked
        if (passage := tree.nodes[line[pos]].passage) is not None
    )
    # Local search keeps only the current state in memory.
    return SearchResult("hill_climbing", hits, len(value), 1, trace=tuple(trace))


def run_search(
    algorithm: str, tree: SearchTree, question: str, k: int, embed: Embed
) -> SearchResult:
    """Run one algorithm and time it, embedding included for those that use a heuristic."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm!r}; expected one of {list(ALGORITHMS)}")
    started = time.perf_counter()
    if algorithm == "bfs":
        result = breadth_first(tree, question, k)
    elif algorithm == "dfs":
        result = depth_first(tree, question, k)
    else:
        heuristic = Heuristic(tree, question, np.asarray(embed(question), dtype=np.float32))
        if algorithm == "best_first":
            result = greedy_best_first(tree, heuristic, k)
        elif algorithm == "beam":
            result = beam_search(tree, heuristic, k)
        else:
            # Seeded by the question, so the same question always climbs the same way.
            result = hill_climbing(tree, heuristic, k, seed=zlib.crc32(question.encode()))
    return replace(result, seconds=time.perf_counter() - started)
