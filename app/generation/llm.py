"""Picks the hosted LLM from `settings.llm_provider` ("groq" or "gemini").

The only place that knows which provider is configured. Everything else asks
for a `StructuredClient` (answers) or a `GuideClient` (upload guides).
"""

from __future__ import annotations

from app.core.config import settings
from app.generation.gemini import GeminiClient, StructuredClient
from app.generation.groq import GroqClient
from app.generation.guide import GeminiGuideClient, GuideClient
from app.generation.planner import GeminiPlannerClient, PlannerClient


def answer_client() -> StructuredClient:
    return GroqClient() if settings.llm_provider == "groq" else GeminiClient()


def planner_client() -> PlannerClient:
    return GroqClient() if settings.llm_provider == "groq" else GeminiPlannerClient()


def guide_client() -> GuideClient:
    return GroqClient() if settings.llm_provider == "groq" else GeminiGuideClient()


def llm_label() -> str:
    """The configured model's name only (no provider), for the UI."""
    if settings.llm_provider == "groq":
        return settings.groq_model.split("/")[-1]
    return settings.gemini_model
