"""
Shared dependencies for the routes.

FastAPI calls these for us (dependency injection). In tests we swap them
for fakes with app.dependency_overrides, so no real Gemini/Qdrant/Redis is needed.

@lru_cache on a function with no arguments = "create it once, then reuse it".
Clients like Qdrant and Redis keep a connection pool, so one shared client is right.
"""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from redis import Redis
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.integrations.chat_memory import ChatMemory, RedisChatMemory
from app.integrations.embeddings import Embedder, GeminiEmbedder
from app.integrations.llm import ChatModel, GeminiChatModel
from app.integrations.vector_store import QdrantVectorStore, VectorStore
from app.services.booking_service import BookingService
from app.services.chat_service import ChatService
from app.services.ingestion_service import IngestionService

# Write "db: DbSession" in a route instead of "db: Session = Depends(get_db)"
DbSession = Annotated[Session, Depends(get_db)]


# ---------- external clients (one each for the whole app) ----------


@lru_cache
def get_genai_client() -> genai.Client:
    # The SDK retries busy/failed calls by itself (5 times, waiting up to 60 s).
    # That could keep a user waiting for minutes, so we keep it short:
    # 2 attempts per model and give up on one call after 30 s, then our own
    # fallback moves on to the next model (see GeminiChatModel).
    http_options = types.HttpOptions(
        timeout=30_000,  # milliseconds
        retry_options=types.HttpRetryOptions(attempts=2, initial_delay=1.0, max_delay=4.0),
    )
    return genai.Client(api_key=settings.gemini_api_key, http_options=http_options)


@lru_cache
def get_embedder() -> Embedder:
    return GeminiEmbedder(get_genai_client(), settings.embedding_model, settings.embedding_dimensions)


@lru_cache
def get_chat_model() -> ChatModel:
    return GeminiChatModel(get_genai_client(), settings.chat_models)


@lru_cache
def get_vector_store() -> VectorStore:
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=10)
    return QdrantVectorStore(client, settings.qdrant_collection, settings.embedding_dimensions)


@lru_cache
def get_chat_memory() -> ChatMemory:
    # decode_responses=True: Redis gives us str instead of bytes
    redis = Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=5)
    return RedisChatMemory(redis, settings.chat_history_messages, settings.chat_session_ttl_seconds)


EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
ChatModelDep = Annotated[ChatModel, Depends(get_chat_model)]
VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
ChatMemoryDep = Annotated[ChatMemory, Depends(get_chat_memory)]


# ---------- services (a new one per request, with that request's db session) ----------


def get_ingestion_service(db: DbSession, embedder: EmbedderDep, vector_store: VectorStoreDep) -> IngestionService:
    return IngestionService(db, embedder, vector_store, settings.max_upload_bytes)


def get_booking_service(db: DbSession) -> BookingService:
    return BookingService(db, settings.tz)


BookingServiceDep = Annotated[BookingService, Depends(get_booking_service)]


def get_chat_service(
    chat_model: ChatModelDep,
    embedder: EmbedderDep,
    vector_store: VectorStoreDep,
    memory: ChatMemoryDep,
    booking_service: BookingServiceDep,
) -> ChatService:
    return ChatService(
        chat_model=chat_model,
        embedder=embedder,
        vector_store=vector_store,
        memory=memory,
        booking_service=booking_service,
        top_k=settings.retrieval_top_k,
        tz=settings.tz,
    )


IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
