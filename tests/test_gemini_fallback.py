"""
Tests for GeminiChatModel's fallback: if the main model is overloaded,
the next model in the list is tried. No real Gemini is called.
"""

from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types

from app.core.exceptions import ExternalServiceError
from app.integrations.llm import GeminiChatModel
from app.schemas.chat import ChatMessage, ChatRole


class StubModels:
    """Plays the part of client.models: fails for some models, answers for others."""

    def __init__(self, failures: dict[str, int]) -> None:
        self.failures = failures  # model name -> HTTP status code to fail with
        self.tried: list[str] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> types.GenerateContentResponse:
        self.tried.append(model)
        if model in self.failures:
            code = self.failures[model]
            error_class = genai_errors.ServerError if code >= 500 else genai_errors.ClientError
            raise error_class(code, {"error": {"code": code, "message": "nope", "status": "X"}})
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=f"from {model}")]))]
        )


class StubClient:
    def __init__(self, models: StubModels) -> None:
        self.models = models


def run(failures: dict[str, int]) -> tuple[str, list[str]]:
    stub = StubModels(failures)
    model = GeminiChatModel(StubClient(stub), ["main", "backup-1", "backup-2"])  # type: ignore[arg-type]
    reply = model.generate(system_prompt="s", messages=[ChatMessage(role=ChatRole.USER, content="hi")])
    return reply.text, stub.tried


def test_uses_main_model_when_it_works() -> None:
    assert run({}) == ("from main", ["main"])


def test_falls_back_when_main_is_overloaded() -> None:
    assert run({"main": 503, "backup-1": 429}) == ("from backup-2", ["main", "backup-1", "backup-2"])


def test_all_overloaded_is_a_503_for_the_user() -> None:
    with pytest.raises(ExternalServiceError, match="busy"):
        run({"main": 503, "backup-1": 503, "backup-2": 503})


def test_bad_api_key_does_not_try_other_models() -> None:
    stub = StubModels({"main": 400})
    model = GeminiChatModel(StubClient(stub), ["main", "backup-1"])  # type: ignore[arg-type]
    with pytest.raises(ExternalServiceError, match="LLM service error"):
        model.generate(system_prompt="s", messages=[ChatMessage(role=ChatRole.USER, content="hi")])
    assert stub.tried == ["main"]
