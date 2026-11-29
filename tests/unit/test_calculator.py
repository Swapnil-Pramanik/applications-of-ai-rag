"""The calculator tool: exact arithmetic for the LLM, and nothing but arithmetic."""

from __future__ import annotations

import pytest

from app.generation.calculator import (
    CalculationError,
    evaluate,
    fill_in,
    format_number,
    run_all,
)


def test_the_booklet_sum_the_model_got_wrong() -> None:
    # The model listed these eight semester totals and then said 150.
    assert evaluate("17+24+25+25+26+19+12+12", {}) == 160


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("1/160*100", 0.625),
        ("(20 - 4) * 2", 32),
        ("-3 + 5", 2),
        ("20 ÷ 125 × 100", 16),
        ("1,250 + 750", 2000),
        ("12.5%", 12.5),
    ],
)
def test_arithmetic(expression: str, value: float) -> None:
    assert evaluate(expression, {}) == pytest.approx(value)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "open('x')",
        "2 ** 1000000",
        "[1, 2]",
        "1 if 1 else 2",
        "a.b",
        "1/0",
        "x" * 400,
        "1 +",
    ],
)
def test_anything_but_plain_arithmetic_is_refused(expression: str) -> None:
    with pytest.raises(CalculationError):
        evaluate(expression, {})


def test_later_calculations_can_use_earlier_ones_and_failures_do_not_stop_the_rest() -> None:
    results = run_all(
        [
            ("total_credits", "17+24+25+25+26+19+12+12"),
            ("bad", "total_credits +"),
            ("share", "1/total_credits*100"),
            ("not a name", "1+1"),
            ("uses_bad", "bad * 2"),
        ]
    )
    shown = {r.name: r.shown for r in results}
    assert shown["total_credits"] == "160" and shown["share"] == format_number(0.625)
    assert shown["bad"] == "?" and results[1].error
    assert shown["not a name"] == "?" and shown["uses_bad"] == "?"


def test_numbers_are_formatted_for_people() -> None:
    assert format_number(160.0) == "160"
    assert format_number(0.625) == "0.63"  # half-up, as people round
    assert format_number(1 / 3 * 100) == "33.33"
    assert format_number(12.5) == "12.5"
    assert format_number(16.0000000001) == "16"


def test_placeholders_are_filled_and_unknown_ones_left_alone() -> None:
    results = run_all([("total", "100+60"), ("share", "1/total*100")])
    text = "Research is {share}% of {total} credits; {other} stays."
    share = format_number(0.625)
    assert fill_in(text, results) == f"Research is {share}% of 160 credits; {{other}} stays."
