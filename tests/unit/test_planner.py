"""Query planning: rewriting follow-ups and splitting questions into searches (no network)."""

from __future__ import annotations

import json

import httpx
import pytest

from app.core import config
from app.generation import llm
from app.generation.gemini import GenerationUnavailableError
from app.generation.groq import GroqClient
from app.generation.planner import (
    MAX_QUERIES,
    GeminiPlannerClient,
    QueryPlan,
    build_plan_prompt,
    format_history,
)
from app.generation.schema import Exchange


def test_queries_are_cleaned_deduplicated_and_capped() -> None:
    plan = QueryPlan(
        standalone_question="q",
        search_queries=["  research  credits ", "Research credits", "", "total credits", "a", "b"],
    )
    assert plan.queries("q") == ["research credits", "total credits", "a"][:MAX_QUERIES]


def test_no_queries_falls_back_to_the_question() -> None:
    assert QueryPlan(standalone_question="q", search_queries=[]).queries("the question") == [
        "the question"
    ]


def test_history_is_oldest_first_and_long_answers_are_cut() -> None:
    text = format_history(
        [Exchange("first?", "x" * 600), Exchange("second?", "")], answer_chars=100
    )
    assert text.index("User: first?") < text.index("User: second?")
    assert "x" * 100 + "…" in text and "x" * 101 not in text
    assert "Assistant: (no answer)" in text


def test_the_plan_prompt_carries_the_conversation() -> None:
    prompt = build_plan_prompt("So what percentage is it?", [Exchange("Research credits?", "20.")])
    assert (
        "User: Research credits?" in prompt and "NEW MESSAGE: So what percentage is it?" in prompt
    )
    assert "first question" in build_plan_prompt("q", [])


def groq_returning(content: str) -> GroqClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["response_format"]["json_schema"]["name"] == "QueryPlan"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return GroqClient(httpx.Client(transport=httpx.MockTransport(handler)), api_key="k")


def test_groq_plans_queries() -> None:
    plan = groq_returning(
        json.dumps({"standalone_question": "What %?", "search_queries": ["a", "b"]})
    ).plan_queries("prompt")
    assert plan.standalone_question == "What %?" and plan.search_queries == ["a", "b"]


def test_a_malformed_plan_is_a_failed_call() -> None:
    with pytest.raises(GenerationUnavailableError, match="well-formed plan"):
        groq_returning("not json").plan_queries("prompt")


def test_the_planner_follows_the_configured_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.settings, "llm_provider", "groq")
    assert isinstance(llm.planner_client(), GroqClient)
    monkeypatch.setattr(config.settings, "llm_provider", "gemini")
    assert isinstance(llm.planner_client(), GeminiPlannerClient)


def test_gemini_planner_parses_and_reports_bad_output() -> None:
    class Response:
        def __init__(self, parsed: object):
            self.parsed = parsed

    class Models:
        def __init__(self, parsed: object):
            self._parsed = parsed

        def generate_content(self, **kwargs: object) -> Response:
            return Response(self._parsed)

    class SDK:
        def __init__(self, parsed: object):
            self.models = Models(parsed)

    good = QueryPlan(standalone_question="q", search_queries=["a"])
    assert GeminiPlannerClient(client=SDK(good)).plan_queries("p") == good  # type: ignore[arg-type]
    with pytest.raises(GenerationUnavailableError, match="well-formed plan"):
        GeminiPlannerClient(client=SDK(None)).plan_queries("p")  # type: ignore[arg-type]
