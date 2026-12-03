"""
Conversational RAG API.
"""

from typing import Annotated

from fastapi import APIRouter, Path, status

from app.dependencies import ChatServiceDep
from app.schemas.booking import BookingRead
from app.schemas.chat import SESSION_ID_PATTERN, ChatHistoryResponse, ChatRequest, ChatResponse, SourceChunk

router = APIRouter(prefix="/chat", tags=["Chat"])

SessionId = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    """
    Ask a question about the uploaded documents, or ask to book an interview.
    Send back the returned session_id to continue the same conversation.
    """
    result = service.chat(request.message, request.session_id)
    return ChatResponse(
        session_id=result.session_id,
        answer=result.answer,
        sources=[
            SourceChunk(
                document_id=hit.document_id,
                filename=hit.filename,
                chunk_index=hit.chunk_index,
                score=round(hit.score, 4),
                text=hit.text,
            )
            for hit in result.sources
        ],
        booking=BookingRead.model_validate(result.booking) if result.booking else None,
    )


@router.get("/{session_id}/history", response_model=ChatHistoryResponse)
def get_history(session_id: SessionId, service: ChatServiceDep) -> ChatHistoryResponse:
    """The messages remembered for this session (empty if it expired or never existed)."""
    return ChatHistoryResponse(session_id=session_id, messages=service.get_history(session_id))


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def clear_history(session_id: SessionId, service: ChatServiceDep) -> None:
    """Forget this conversation."""
    service.clear_history(session_id)
