"""
Fake versions of the external services, used only in tests.

They follow the same interfaces (Protocols) as the real classes, which is why
the app accepts them without any change.
"""

import hashlib
import re
from collections.abc import Sequence
from typing import Any

from app.integrations.llm import LLMReply, ToolCall, ToolDefinition
from app.schemas.chat import ChatMessage

DIMENSIONS = 64


class FakeEmbedder:
    """
    A "bag of words" embedder: each word adds 1 to a slot chosen by its hash.
    Texts sharing words get similar vectors, so search really works in tests,
    without calling Gemini.
    """

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vector(text)

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
            vector[slot] += 1.0
        vector[0] += 0.01  # never an all-zero vector (cosine needs a length)
        return vector


class FakeChatModel:
    """
    A scripted LLM. Tests queue the replies it should give, and every call is
    recorded so tests can check exactly what was sent to the "LLM".
    If nothing is queued it answers "fake answer".
    """

    def __init__(self) -> None:
        self.replies: list[LLMReply] = []
        self.calls: list[dict[str, Any]] = []

    def queue(self, text: str = "", tool_calls: list[ToolCall] | None = None) -> None:
        self.replies.append(LLMReply(text=text, tool_calls=tool_calls or []))

    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> LLMReply:
        self.calls.append({"system_prompt": system_prompt, "messages": list(messages), "tools": list(tools)})
        if self.replies:
            return self.replies.pop(0)
        return LLMReply(text="fake answer")
