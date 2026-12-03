"""
The chat LLM (Gemini).

Like embeddings, the app only sees the `ChatModel` interface:
  generate(system prompt, conversation, tools) -> LLMReply (text and/or tool calls)

Tools (function calling): we describe a function, e.g. book_interview(name,
email, date, time). Gemini does not run it. When the user wants to book and
gave all the details, Gemini replies with "call book_interview with these
arguments" instead of text. Our own code then checks and saves the booking.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.exceptions import ExternalServiceError
from app.schemas.chat import ChatMessage, ChatRole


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


class GeminiChatModel:
    def __init__(self, client: genai.Client, model: str, temperature: float = 0.2) -> None:
        self._client = client
        self._model = model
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

        try:
            response = self._client.models.generate_content(model=self._model, contents=contents, config=config)
        except genai_errors.APIError as exc:
            raise ExternalServiceError(f"LLM service error: {exc.message or exc}") from exc

        tool_calls = [
            ToolCall(name=call.name or "", arguments=dict(call.args or {})) for call in (response.function_calls or [])
        ]
        return LLMReply(text=_text_of(response), tool_calls=tool_calls)


def _text_of(response: types.GenerateContentResponse) -> str:
    """Join the text parts of the answer, skipping the model's hidden "thinking"."""
    if not response.candidates:
        return ""
    content = response.candidates[0].content
    if content is None or not content.parts:
        return ""
    return "".join(part.text for part in content.parts if part.text and not part.thought).strip()
