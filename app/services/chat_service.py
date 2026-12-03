"""
Conversational RAG, written by hand (no LangChain RetrievalQAChain).

For every message:
  1. Load the conversation so far from Redis.
  2. Rewrite a follow-up ("how many days is it?") into a standalone search query
     ("how many days of paid leave do employees get?"). Skipped for the first message.
  3. Embed that query and find the most similar chunks in Qdrant.
  4. Send the LLM: rules + those chunks (system prompt) + the conversation,
     and offer it the book_interview tool.
  5. If the LLM asked to book: check and save the booking, and reply with a
     confirmation (or with what is wrong). Otherwise use the LLM's answer.
  6. Save the user's message and the answer back to Redis.
"""

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from app.integrations.chat_memory import ChatMemory
from app.integrations.embeddings import Embedder
from app.integrations.llm import ChatModel, ToolCall
from app.integrations.vector_store import SearchHit, VectorStore
from app.models.booking import Booking
from app.schemas.chat import ChatMessage, ChatRole
from app.services import prompts
from app.services.booking_service import BOOK_INTERVIEW_TOOL, BookingRejected, BookingService

logger = logging.getLogger(__name__)

# How many earlier messages the rewrite step looks at (recent ones matter most)
REWRITE_HISTORY_MESSAGES = 6

FALLBACK_ANSWER = "Sorry, I couldn't come up with an answer. Could you rephrase your question?"


@dataclass(frozen=True)
class ChatResult:
    session_id: str
    answer: str
    sources: list[SearchHit]
    booking: Booking | None = None


class ChatService:
    def __init__(
        self,
        *,
        chat_model: ChatModel,
        embedder: Embedder,
        vector_store: VectorStore,
        memory: ChatMemory,
        booking_service: BookingService,
        top_k: int,
        tz: ZoneInfo,
    ) -> None:
        self._chat_model = chat_model
        self._embedder = embedder
        self._vector_store = vector_store
        self._memory = memory
        self._booking_service = booking_service
        self._top_k = top_k
        self._tz = tz

    def chat(self, message: str, session_id: str | None = None) -> ChatResult:
        session_id = session_id or uuid.uuid4().hex
        history = self._memory.get_history(session_id)

        # Retrieval
        search_query = self._standalone_query(history, message)
        hits = self._vector_store.search(self._embedder.embed_query(search_query), limit=self._top_k)

        # Generation (the LLM may answer, or ask to book an interview)
        reply = self._chat_model.generate(
            system_prompt=prompts.build_answer_system_prompt(hits, datetime.now(self._tz)),
            messages=[*history, ChatMessage(role=ChatRole.USER, content=message)],
            tools=[BOOK_INTERVIEW_TOOL],
        )

        booking: Booking | None = None
        booking_call = _find_tool_call(reply.tool_calls, BOOK_INTERVIEW_TOOL.name)
        if booking_call is not None:
            answer, booking = self._book(booking_call, session_id)
        else:
            answer = reply.text or FALLBACK_ANSWER

        # Memory
        self._memory.add_messages(
            session_id,
            [
                ChatMessage(role=ChatRole.USER, content=message),
                ChatMessage(role=ChatRole.ASSISTANT, content=answer),
            ],
        )
        return ChatResult(session_id=session_id, answer=answer, sources=hits, booking=booking)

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

    def _book(self, call: ToolCall, session_id: str) -> tuple[str, Booking | None]:
        """Run the booking the LLM asked for. Returns (answer for the user, booking or None)."""
        try:
            booking = self._booking_service.book_from_tool_call(call.arguments, session_id)
        except BookingRejected as exc:
            # Tell the user what's wrong. This answer is saved in the history,
            # so on the next message the LLM knows what to ask for again.
            return f"I couldn't book the interview yet. {exc}", None

        # We write the confirmation ourselves (not the LLM), so it always
        # shows exactly what was saved.
        answer = (
            f"Your interview is booked, {booking.name}. "
            f"Date: {booking.interview_date:%A, %d %B %Y}, time: {booking.interview_time:%H:%M} ({self._tz.key}). "
            f"We will contact you at {booking.email}."
        )
        return answer, booking

    def get_history(self, session_id: str) -> list[ChatMessage]:
        return self._memory.get_history(session_id)

    def clear_history(self, session_id: str) -> None:
        self._memory.clear(session_id)


def _find_tool_call(tool_calls: Sequence[ToolCall], name: str) -> ToolCall | None:
    return next((call for call in tool_calls if call.name == name), None)
