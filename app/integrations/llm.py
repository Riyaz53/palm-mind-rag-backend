"""
The chat LLM (Gemini).

Like embeddings, the app only sees the `ChatModel` interface:
  generate(system prompt, conversation, tools) -> LLMReply (text and/or tool calls)

Tools (function calling): we describe a function, e.g. book_interview(name,
email, date, time). Gemini does not run it. When the user wants to book and
gave all the details, Gemini replies with "call book_interview with these
arguments" instead of text. Our own code then checks and saves the booking.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.exceptions import ExternalServiceError
from app.schemas.chat import ChatMessage, ChatRole

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolDefinition:
    """A function the LLM may ask us to call. `parameters` is a JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMReply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatModel(Protocol):
    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> LLMReply: ...


# "Busy, try again later" errors: worth trying the next model for these
_OVERLOADED_STATUS_CODES = {429, 500, 503, 504}


class GeminiChatModel:
    def __init__(self, client: genai.Client, models: Sequence[str], temperature: float = 0.2) -> None:
        if not models:
            raise ValueError("At least one chat model is required")
        self._client = client
        # The first model is used normally. The others are only tried when it
        # is overloaded (free-tier models often return "503 high demand").
        self._models = list(models)
        # Low temperature = more factual, less "creative" answers
        self._temperature = temperature

    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> LLMReply:
        # Gemini calls the assistant role "model"
        contents = [
            types.Content(
                role="user" if message.role == ChatRole.USER else "model",
                parts=[types.Part.from_text(text=message.content)],
            )
            for message in messages
        ]

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self._temperature,
            # We run tools ourselves, so turn off the SDK's automatic calling
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if tools:
            config.tools = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=tool.name,
                            description=tool.description,
                            parameters_json_schema=tool.parameters,
                        )
                        for tool in tools
                    ]
                )
            ]

        response = self._generate_with_fallback(contents, config)
        tool_calls = [
            ToolCall(name=call.name or "", arguments=dict(call.args or {})) for call in (response.function_calls or [])
        ]
        return LLMReply(text=_text_of(response), tool_calls=tool_calls)


    def _generate_with_fallback(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        last_error: genai_errors.APIError | None = None
        for model in self._models:
            try:
                return self._client.models.generate_content(model=model, contents=contents, config=config)
            except genai_errors.APIError as exc:
                if exc.code not in _OVERLOADED_STATUS_CODES:
                    # e.g. wrong API key or bad request: another model won't help
                    raise ExternalServiceError(f"LLM service error: {exc.message or exc}") from exc
                logger.warning("Model %s is unavailable (%s), trying the next one", model, exc.code)
                last_error = exc
        raise ExternalServiceError("The LLM service is busy right now. Please try again in a moment.") from last_error


def _text_of(response: types.GenerateContentResponse) -> str:
    """Join the text parts of the answer, skipping the model's hidden "thinking"."""
    if not response.candidates:
        return ""
    content = response.candidates[0].content
    if content is None or not content.parts:
        return ""
    return "".join(part.text for part in content.parts if part.text and not part.thought).strip()
