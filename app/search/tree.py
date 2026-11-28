"""The search space: the selected documents arranged as a tree.

    Notebook (root)
     └─ Document          one per uploaded file
         └─ Section       a block of SECTION_PAGES consecutive pages
             └─ Page
                 └─ Passage   a chunk of text; the only nodes that can be goals

Every node carries a vector: a passage's is its BGE embedding, and a parent's
is the normalised mean of its children's. That is what lets an informed search
estimate, before opening a node, how promising everything beneath it is.

Every node also keeps a keyword set (lower-cased, stopwords removed): a
passage's own words, and for a parent the union of everything beneath it. The
uninformed goal test reads the passage sets; the informed heuristic reads all
of them, weighted by how rare each word is (`idf`).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from app.retrieval.sparse import tokenize

SECTION_PAGES = 10

NodeKind = Literal["notebook", "document", "section", "page", "passage"]


class PassageLike(Protocol):
    """What the tree needs from a chunk (`EmbeddedChunk` satisfies it)."""

    @property
    def vector_id(self) -> int: ...
    @property
    def text(self) -> str: ...
    @property
    def page_number(self) -> int: ...
    @property
    def chunk_index(self) -> int: ...
    @property
    def source_filename(self) -> str: ...


@dataclass
class Node:
    id: int
    kind: NodeKind
    label: str
    depth: int
    children: list[int] = field(default_factory=list)
    passage: int | None = None  # index into SearchTree.passages, for passage nodes only


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


class SearchTree:
    def __init__(self, passages: Sequence[PassageLike], vectors: np.ndarray):
        if len(passages) != len(vectors):
            raise ValueError("passages and vectors must be the same length")
        self.passages = list(passages)
        self.keywords = [frozenset(tokenize(p.text)) for p in self.passages]
        self.nodes: list[Node] = []
        node_vectors: list[np.ndarray] = []
        dim = vectors.shape[1] if vectors.ndim == 2 else 0

        def add(kind: NodeKind, label: str, depth: int, passage: int | None = None) -> Node:
            node = Node(len(self.nodes), kind, label, depth, passage=passage)
            self.nodes.append(node)
            node_vectors.append(np.zeros(dim, dtype=np.float32))
            return node

        root = add("notebook", "Notebook", 0)
        # Group passages by document, then section, then page, keeping reading order.
        documents: dict[str, dict[int, dict[int, list[int]]]] = {}
        for i, p in enumerate(self.passages):
            section = (p.page_number - 1) // SECTION_PAGES
            pages = documents.setdefault(p.source_filename, {}).setdefault(section, {})
            pages.setdefault(p.page_number, []).append(i)

        for filename, sections in documents.items():
            doc = add("document", filename, 1)
            root.children.append(doc.id)
            for section, pages in sections.items():
                first = section * SECTION_PAGES + 1
                sec = add("section", f"{filename} pp. {first}-{first + SECTION_PAGES - 1}", 2)
                doc.children.append(sec.id)
                for page_number, indices in pages.items():
                    page = add("page", f"{filename} p. {page_number}", 3)
                    sec.children.append(page.id)
                    for i in indices:
                        leaf = add("passage", f"{filename} p. {page_number} #{i}", 4, passage=i)
                        page.children.append(leaf.id)
                        node_vectors[leaf.id] = np.asarray(vectors[i], dtype=np.float32)

        # Parents get the normalised mean of their children, deepest first.
        for node in sorted(self.nodes, key=lambda n: -n.depth):
            if node.children:
                node_vectors[node.id] = _unit(
                    np.mean([node_vectors[c] for c in node.children], axis=0)
                )

        self.vectors = np.vstack(node_vectors).astype(np.float32)
        # Keyword set per node: a parent knows every word used anywhere beneath it.
        self.node_keywords: list[frozenset[str]] = [frozenset()] * len(self.nodes)
        for node in sorted(self.nodes, key=lambda n: -n.depth):
            if node.passage is not None:
                self.node_keywords[node.id] = self.keywords[node.passage]
            else:
                self.node_keywords[node.id] = frozenset().union(
                    *(self.node_keywords[c] for c in node.children)
                )
        # Rare words say more about where an answer is than common ones.
        counts = Counter(word for words in self.keywords for word in words)
        total = max(len(self.passages), 1)
        self.idf = {word: math.log(1 + total / n) for word, n in counts.items()}
        self.unseen_idf = math.log(1 + total)

        # Passage node ids in reading order: the "line" hill climbing walks along.
        self.passage_nodes = [n.id for n in self.nodes if n.kind == "passage"]

    def keyword_match(self, question_terms: frozenset[str], node_id: int) -> float:
        """Share of the question's keywords found under this node, weighted by rarity."""
        if not question_terms:
            return 0.0
        weight = {w: self.idf.get(w, self.unseen_idf) for w in question_terms}
        found = sum(weight[w] for w in question_terms if w in self.node_keywords[node_id])
        return found / sum(weight.values())

    @property
    def root(self) -> Node:
        return self.nodes[0]

    def __len__(self) -> int:
        return len(self.nodes)
