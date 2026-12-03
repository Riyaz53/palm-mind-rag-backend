"""
Conversational RAG, written by hand (no LangChain RetrievalQAChain).

For every message:
  1. Load the conversation so far from Redis.
  2. Rewrite a follow-up ("how many days is it?") into a standalone search query
     ("how many days of paid leave do employees get?"). Skipped for the first message.
  3. Embed that query and find the most similar chunks in Qdrant.
  4. Send the LLM: rules + those chunks (system prompt) + the conversation.
  5. Save the user's message and the answer back to Redis.
"""

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from app.integrations.chat_memory import ChatMemory
from app.integrations.embeddings import Embedder
from app.integrations.llm import ChatModel
from app.integrations.vector_store import SearchHit, VectorStore
from app.schemas.chat import ChatMessage, ChatRole
from app.services import prompts

logger = logging.getLogger(__name__)

# How many earlier messages the rewrite step looks at (recent ones matter most)
REWRITE_HISTORY_MESSAGES = 6

FALLBACK_ANSWER = "Sorry, I couldn't come up with an answer. Could you rephrase your question?"


@dataclass(frozen=True)
class ChatResult:
    session_id: str
    answer: str
    sources: list[SearchHit]


class ChatService:
    def __init__(
        self,
        *,
        chat_model: ChatModel,
        embedder: Embedder,
        vector_store: VectorStore,
        memory: ChatMemory,
        top_k: int,
    ) -> None:
        self._chat_model = chat_model
        self._embedder = embedder
        self._vector_store = vector_store
        self._memory = memory
        self._top_k = top_k

    def chat(self, message: str, session_id: str | None = None) -> ChatResult:
        session_id = session_id or uuid.uuid4().hex
        history = self._memory.get_history(session_id)

        search_query = self._standalone_query(history, message)
        hits = self._vector_store.search(self._embedder.embed_query(search_query), limit=self._top_k)

        reply = self._chat_model.generate(
            system_prompt=prompts.build_answer_system_prompt(hits),
            messages=[*history, ChatMessage(role=ChatRole.USER, content=message)],
        )
        answer = reply.text or FALLBACK_ANSWER

        self._memory.add_messages(
            session_id,
            [
                ChatMessage(role=ChatRole.USER, content=message),
                ChatMessage(role=ChatRole.ASSISTANT, content=answer),
            ],
        )
        return ChatResult(session_id=session_id, answer=answer, sources=hits)

    def _standalone_query(self, history: Sequence[ChatMessage], message: str) -> str:
        """Multi-turn support: make the search query understandable on its own."""
        if not history:
            return message  # first message: nothing to resolve
        reply = self._chat_model.generate(
            system_prompt=prompts.REWRITE_SYSTEM_PROMPT,
            messages=[
                ChatMessage(
                    role=ChatRole.USER,
                    content=prompts.build_rewrite_request(history[-REWRITE_HISTORY_MESSAGES:], message),
                )
            ],
        )
        query = reply.text.strip() or message
        logger.debug("Rewrote %r -> %r", message, query)
        return query

    def get_history(self, session_id: str) -> list[ChatMessage]:
        return self._memory.get_history(session_id)

    def clear_history(self, session_id: str) -> None:
        self._memory.clear(session_id)
