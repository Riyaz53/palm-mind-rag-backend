"""
Chat messages and the chat API's request/response bodies.
"""

from enum import StrEnum

from pydantic import BaseModel, Field

from app.schemas.booking import BookingRead

# Session ids are used inside Redis keys, so only allow safe characters
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """One message of a conversation (stored in Redis, sent to the LLM)."""

    role: ChatRole
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, examples=["How many days of leave do employees get?"])
    # Leave empty to start a new conversation; send the returned id to continue it
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)


class SourceChunk(BaseModel):
    """A document chunk the answer was based on."""

    document_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceChunk]
    # Filled only when this message created an interview booking
    booking: BookingRead | None = None


class ChatHistoryResponse(BaseModel):
    session_id: str
    messages: list[ChatMessage]
