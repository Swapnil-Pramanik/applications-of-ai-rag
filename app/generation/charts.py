"""Checks a chart the model wants to draw before the app draws it.

A `chart` claim carries its data as a Markdown table: the first column holds the
labels (years, semesters, categories), every other column one numeric series.
The app draws it as a bar, line or pie chart. A drawn chart looks precise, so it
must not show a number the documents do not contain:

1. **Shape.** At least two rows, a label column, and at least one column whose
   every cell is a number. Otherwise it is not chart data.
2. **Grounding.** Every number in the chart must appear in one of the passages
   the claim cites, or be a result of the calculator (whose inputs come from the
   passages). A number counts as present when the passage's number rounds to it
   (the passage says 0.625, the chart says 0.63).

A chart that fails either check is not drawn: `assemble` shows it as a plain
table (or a paragraph if it is not even a table), still with its citations.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
# What may surround a number in a chart cell: markdown emphasis, units, ≈ marks.
_CELL_NOISE = re.compile(r"[*_`≈~$€£¥%\s]|\b(?:USD|INR|Rs\.?|m|bn|k)\b", re.IGNORECASE)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def split_tables(text: str) -> list[str]:
    """Several Markdown tables written into one block, as one string per table.

    A table starts at a header row followed by a |---| separator row; anything between
    tables (a blank line, a stray sentence) is dropped. Text with fewer than two tables
    comes back unchanged.
    """
    lines = text.splitlines()
    is_sep = [
        "|" in line and all(re.fullmatch(r":?-{2,}:?", c) for c in _cells(line) if c)
        for line in lines
    ]
    starts = [i - 1 for i in range(1, len(lines)) if is_sep[i] and "|" in lines[i - 1]]
    if len(starts) < 2:
        return [text]
    tables = []
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        block = [lines[start]] + [line for line in lines[start + 1 : end] if "|" in line]
        tables.append("\n".join(block))
    return tables


FIGURE_TYPE = re.compile(r"^Figure on page \d+ \((line|bar|pie)\b", re.IGNORECASE)


def figure_chart_type(passages: Iterable[str]) -> str | None:
    """The chart type of the figure passages a block cites ("line", "bar", "pie"), if all
    of them are figure readings of one type; None otherwise."""
    kinds = {m.group(1).lower() if (m := FIGURE_TYPE.match(p)) else None for p in passages}
    return kinds.pop() if len(kinds) == 1 else None


def parse_table(text: str) -> tuple[list[str], list[list[str]]] | None:
    """(header, rows) of a Markdown pipe table, or None."""
    lines = [line.strip() for line in text.splitlines() if "|" in line]
    if len(lines) < 2:
        return None
    header = _cells(lines[0])
    rows = [
        _cells(line)
        for line in lines[1:]
        if not all(re.fullmatch(r":?-{2,}:?", c) for c in _cells(line))
    ]
    if not rows:
        return None
    rows = [(row + [""] * len(header))[: len(header)] for row in rows]
    return header, rows


def cell_number(cell: str) -> float | None:
    """The number in a chart cell ("**160**", "62%", "1,200", "≈ 4.5 m"), or None."""
    rest = _CELL_NOISE.sub("", cell)
    if not rest or not _NUMBER.fullmatch(rest):
        return None
    return float(rest.replace(",", ""))


def _decimals(cell: str) -> int:
    match = _NUMBER.search(cell.replace(",", ""))
    if not match or "." not in match.group(0):
        return 0
    return len(match.group(0).split(".")[1])


@dataclass(frozen=True)
class ChartData:
    labels: list[str]
    series: list[tuple[str, list[float]]]
    cells: list[str]  # the numeric cells as written, for the grounding check


def chart_data(text: str) -> ChartData | None:
    """The table as chart data, or None when it is not chartable."""
    table = parse_table(text)
    if table is None:
        return None
    header, rows = table
    if len(rows) < 2 or len(header) < 2:
        return None
    series: list[tuple[str, list[float]]] = []
    cells: list[str] = []
    for col in range(1, len(header)):
        values = [cell_number(row[col]) for row in rows]
        if all(v is not None for v in values):
            series.append((header[col], [v for v in values if v is not None]))
            cells.extend(row[col] for row in rows)
    if not series:
        return None
    return ChartData([row[0] for row in rows], series, cells)


def numbers_in(texts: Iterable[str]) -> list[float]:
    found: list[float] = []
    for text in texts:
        for match in _NUMBER.findall(text):
            try:
                found.append(float(match.replace(",", "")))
            except ValueError:
                continue
    return found


def _rounded(value: float, places: int) -> Decimal:
    """Half-up, as people (and the calculator) round: 0.625 -> 0.63, not Python's 0.62."""
    return Decimal(repr(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def is_grounded(data: ChartData, sources: Iterable[str], computed: Iterable[float]) -> bool:
    """Every number in the chart appears in the cited passages or the calculator's results."""
    known = numbers_in(sources) + list(computed)
    for cell in data.cells:
        value = cell_number(cell)
        if value is None:
            return False
        places = _decimals(cell)
        if not any(_rounded(k, places) == _rounded(value, places) for k in known):
            return False
    return True
