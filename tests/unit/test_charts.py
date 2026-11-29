"""Chart blocks: a chart is drawn only from numbers that are in the cited passages."""

from __future__ import annotations

from app.generation.charts import cell_number, chart_data, is_grounded, numbers_in
from app.generation.citations import assemble
from app.generation.schema import ModelAnswer, ModelCalculation, ModelClaim
from app.retrieval.base import RetrievedChunk

TABLE = "| Year | Students |\n|---|---|\n| 2020 | 120 |\n| 2021 | 145 |\n| 2022 | 180 |"
PASSAGE = (
    "Figure on page 1 (bar chart): Students enrolled per year\n2020 = 120; 2021 = 145; 2022 = 180"
)


def chunk(text: str, vector_id: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        vector_id=vector_id,
        score=1.0,
        text=text,
        source_filename="report.pdf",
        page_number=1,
        chunk_index=vector_id,
    )


def test_cells_read_as_numbers_through_markdown_units_and_estimates() -> None:
    assert cell_number("**160**") == 160
    assert cell_number("≈62") == 62
    assert cell_number("1,200") == 1200
    assert cell_number("45%") == 45
    assert cell_number("Semester I") is None
    assert cell_number("") is None


def test_chart_data_needs_two_rows_and_a_numeric_column() -> None:
    data = chart_data(TABLE)
    assert data is not None
    assert data.labels == ["2020", "2021", "2022"]
    assert data.series == [("Students", [120.0, 145.0, 180.0])]
    assert chart_data("| Year | Students |\n|---|---|\n| 2020 | 120 |") is None  # one row
    assert chart_data("| Name | Role |\n|---|---|\n| A | x |\n| B | y |") is None  # no numbers


def test_text_columns_are_left_out_of_the_series() -> None:
    data = chart_data(
        "| Year | Note | Students |\n|---|---|---|\n| 2020 | low | 120 |\n| 2021 | high | 145 |"
    )
    assert data is not None
    assert [name for name, _ in data.series] == ["Students"]


def test_grounding_needs_every_number_in_the_sources_allowing_rounding() -> None:
    data = chart_data(TABLE)
    assert data is not None
    assert is_grounded(data, [PASSAGE], [])
    assert not is_grounded(data, ["2020 = 120; 2021 = 145"], [])  # 180 is nowhere
    rounded = chart_data("| Part | Share |\n|---|---|\n| A | 0.63 |\n| B | 0.38 |")
    assert rounded is not None
    assert is_grounded(rounded, ["A is 0.625 and B is 0.375"], [])
    assert numbers_in(["1,200 and 3.5"]) == [1200.0, 3.5]


def test_a_grounded_chart_is_drawn_with_its_type() -> None:
    answer = assemble(
        ModelAnswer(
            evidence="found",
            claims=[ModelClaim(kind="chart", chart_type="line", text=TABLE, source_ids=[1])],
        ),
        [chunk(PASSAGE)],
    )
    claim = answer.claims[0]
    assert (claim.kind, claim.chart_type) == ("chart", "line")
    assert claim.citations[0].page_number == 1


def test_a_chart_with_a_number_not_in_its_sources_is_shown_as_a_table() -> None:
    answer = assemble(
        ModelAnswer(
            evidence="found",
            claims=[ModelClaim(kind="chart", text=TABLE, source_ids=[1])],
        ),
        [chunk("2020 = 120; 2021 = 145")],
    )
    assert (answer.claims[0].kind, answer.claims[0].chart_type) == ("table", None)


def test_calculator_results_may_be_charted() -> None:
    answer = assemble(
        ModelAnswer(
            evidence="found",
            claims=[
                ModelClaim(
                    kind="chart",
                    text="| Part | Credits |\n|---|---|\n| Core | 96 |\n| Total | {total} |",
                    source_ids=[1],
                )
            ],
            calculations=[ModelCalculation(name="total", expression="96+64")],
        ),
        [chunk("Core courses: 96 credits. Electives: 64 credits.")],
    )
    assert answer.claims[0].kind == "chart"
    assert "160" in answer.claims[0].text


def test_a_chart_that_is_not_a_table_falls_back_to_a_paragraph() -> None:
    answer = assemble(
        ModelAnswer(
            evidence="found",
            claims=[ModelClaim(kind="chart", text="Enrolment rose to 180.", source_ids=[1])],
        ),
        [chunk(PASSAGE)],
    )
    assert answer.claims[0].kind == "paragraph"


def test_the_prompt_explains_charts_and_figure_passages() -> None:
    from app.generation.prompts import SYSTEM_INSTRUCTION

    assert '"chart"' in SYSTEM_INSTRUCTION
    assert "chart_type" in SYSTEM_INSTRUCTION
    assert "Figure on page N" in SYSTEM_INSTRUCTION


FIGURE = (
    "Figure on page 3 (line chart): Fact recall (left) and Fact precision (right)\n"
    "Fact recall - plain: 0 = ≈0.305; 20 = ≈0.315; 40 = ≈0.325\n"
    "Fact precision - plain: 0 = ≈0.975; 20 = ≈0.94; 40 = ≈0.96"
)
TWO_TABLES = (
    "| Mixing (%) | Fact recall - plain |\n|---|---|\n| 0 | ≈0.305 |\n| 20 | ≈0.315 |\n"
    "| 40 | ≈0.325 |\n\n"
    "| Mixing (%) | Fact precision - plain |\n|---|---|\n| 0 | ≈0.975 |\n| 20 | ≈0.94 |\n"
    "| 40 | ≈0.96 |"
)


def test_two_tables_in_one_block_are_split() -> None:
    from app.generation.charts import split_tables

    parts = split_tables(TWO_TABLES)
    assert len(parts) == 2
    assert parts[1].startswith("| Mixing (%) | Fact precision - plain |")
    assert split_tables(TABLE) == [TABLE]


def test_a_table_read_from_a_chart_is_redrawn_as_that_chart() -> None:
    """The model answered a question about a plot with a table: the app draws it again."""
    answer = assemble(
        ModelAnswer(
            evidence="found",
            claims=[ModelClaim(kind="table", text=TWO_TABLES, source_ids=[1])],
        ),
        [chunk(FIGURE)],
    )
    assert [(c.kind, c.chart_type) for c in answer.claims] == [("chart", "line"), ("chart", "line")]


def test_a_table_from_ordinary_text_stays_a_table() -> None:
    answer = assemble(
        ModelAnswer(
            evidence="found", claims=[ModelClaim(kind="table", text=TABLE, source_ids=[1])]
        ),
        [chunk("2020 = 120; 2021 = 145; 2022 = 180")],
    )
    assert answer.claims[0].kind == "table"


def test_the_prompt_asks_to_redraw_figures_one_chart_per_panel() -> None:
    from app.generation.prompts import SYSTEM_INSTRUCTION

    assert "redraw it" in SYSTEM_INSTRUCTION
    assert "never two in the same claim" in SYSTEM_INSTRUCTION
