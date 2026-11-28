"""Query planning: understand the question before retrieving anything.

One small LLM call turns what the user typed into:

- `standalone_question`: the question rewritten so it makes sense on its own,
  using the conversation so far. "So what percentage is it of the total?"
  after a question about research credits becomes "What percentage of the
  total credits in the four-year programme are research-work credits?".
- `search_queries`: 1-3 short searches that together find everything the
  answer needs. A question that needs a calculation gets one search per
  ingredient ("research work credits", "total credits of the programme").

The retrieval strategy then runs every search, so a follow-up or a
calculation question retrieves the passages it actually needs. The planner
never answers anything and never sees the documents.
"""

from __future__ import annotations

from typing import Protocol

from google.genai import errors, types
from pydantic import BaseModel, Field

from app.generation.gemini import GeminiClient, GenerationUnavailableError
from app.generation.schema import Exchange

MAX_QUERIES = 3

PLANNER_INSTRUCTION = """\
You prepare searches over a user's uploaded documents. You do not answer the question and you \
do not see the documents.

Given the conversation so far and the user's new message:

- standalone_question: rewrite the new message as one complete question that makes sense without \
the conversation (resolve "it", "that", "so what about ..." from the earlier turns). If it is \
already complete, copy it unchanged.
- search_queries: 1 to 3 short keyword-style searches (3-8 words each) that together would find \
every fact needed to answer. If the answer needs a calculation or a comparison, give one search \
per ingredient (for example, the part and the total). Use the words the documents are likely to \
use. Do not repeat the same search.
"""


class QueryPlan(BaseModel):
    standalone_question: str = Field(description="The question, complete on its own.")
    search_queries: list[str] = Field(
        description="1-3 short searches that together find every fact the answer needs."
    )

    def queries(self, fallback: str) -> list[str]:
        """The searches, de-duplicated and capped; the question itself if there are none."""
        seen: dict[str, str] = {}
        for query in self.search_queries:
            cleaned = " ".join(query.split())
            if cleaned:
                seen.setdefault(cleaned.casefold(), cleaned)
        return list(seen.values())[:MAX_QUERIES] or [fallback]


def format_history(history: list[Exchange], *, answer_chars: int = 500) -> str:
    """Earlier turns, oldest first, answers shortened so the prompt stays small."""
    lines = []
    for turn in history:
        answer = turn.answer.strip()
        if len(answer) > answer_chars:
            answer = answer[:answer_chars].rstrip() + "…"
        lines.append(f"User: {turn.question.strip()}\nAssistant: {answer or '(no answer)'}")
    return "\n\n".join(lines)


def build_plan_prompt(question: str, history: list[Exchange]) -> str:
    conversation = format_history(history) if history else "(this is the first question)"
    return f"CONVERSATION SO FAR:\n{conversation}\n\nNEW MESSAGE: {question}"


class PlannerClient(Protocol):
    def plan_queries(self, prompt: str) -> QueryPlan: ...


class GeminiPlannerClient(GeminiClient):
    """Same client, timeouts and retry policy as answering; different schema and prompt."""

    def plan_queries(self, prompt: str) -> QueryPlan:
        config = types.GenerateContentConfig(
            http_options=self._http_options(),
            system_instruction=PLANNER_INSTRUCTION,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            response_mime_type="application/json",
            response_schema=QueryPlan,
            temperature=0.0,
            max_output_tokens=300,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        )
        try:
            response = self.client.models.generate_content(
                model=self._model, contents=prompt, config=config
            )
        except errors.APIError as exc:
            raise GenerationUnavailableError(
                f"Gemini request failed ({exc.code}): {exc.message}", status_code=exc.code
            ) from exc
        if not isinstance(response.parsed, QueryPlan):
            raise GenerationUnavailableError("Gemini did not return a well-formed plan.")
        return response.parsed
