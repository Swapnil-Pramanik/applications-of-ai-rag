"""A calculator tool for the LLM: it writes the arithmetic, Python does it.

Language models are unreliable at arithmetic (on the syllabus booklet the
model listed the eight semester totals correctly and then summed them to 150
instead of 160). So the answer schema lets the model write each computation as
a named expression, e.g.

    total_credits   = 17+24+25+25+26+19+12+12
    research_share  = 1 / total_credits * 100

and refer to the results in its claims as `{total_credits}` and
`{research_share}`. This module evaluates the expressions exactly and puts
the numbers into the text, so the arithmetic in an answer is always right and
the working is shown.

Only numbers, earlier names, + - * / ( ) and unary minus are allowed: the
expressions are parsed with `ast` and walked by hand, never passed to `eval`.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]{0,40})\}")
MAX_EXPRESSION_CHARS = 300


class CalculationError(ValueError):
    pass


@dataclass(frozen=True)
class Calculation:
    name: str
    expression: str
    value: float | None  # None when the expression could not be evaluated
    error: str = ""

    @property
    def shown(self) -> str:
        return format_number(self.value) if self.value is not None else "?"


def format_number(value: float) -> str:
    """Whole numbers without decimals; otherwise up to 2 decimals, trailing zeros dropped."""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    # Half-up, as people round (0.625 -> 0.63), not Python's round-half-even.
    rounded = Decimal(repr(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return str(rounded).rstrip("0").rstrip(".")


def evaluate(expression: str, known: dict[str, float]) -> float:
    """The value of an arithmetic expression over numbers and already-known names."""
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise CalculationError("expression is too long")
    # People (and models) write ×, ÷, − and thousands separators; accept them.
    cleaned = expression.replace("×", "*").replace("÷", "/").replace("−", "-").replace("%", "")
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"not an arithmetic expression: {expression!r}") from exc

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in known:
                raise CalculationError(f"unknown name {node.id!r}")
            return known[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise CalculationError("division by zero")
            result: float = _OPERATORS[type(node.op)](left, right)
            return result
        raise CalculationError(f"only + - * / and numbers are allowed: {expression!r}")

    return walk(tree)


def run_all(items: list[tuple[str, str]]) -> list[Calculation]:
    """Evaluate (name, expression) pairs in order; later ones may use earlier names."""
    known: dict[str, float] = {}
    results = []
    for name, expression in items:
        name = name.strip()
        if not _NAME.match(name):
            results.append(Calculation(name, expression, None, "invalid name"))
            continue
        try:
            value = evaluate(expression, known)
        except CalculationError as exc:
            results.append(Calculation(name, expression, None, str(exc)))
            continue
        known[name] = value
        results.append(Calculation(name, expression, value))
    return results


def fill_in(text: str, calculations: list[Calculation]) -> str:
    """Replace {name} placeholders with computed values ("?" if a calculation failed)."""
    values = {c.name: c.shown for c in calculations}
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), text)
