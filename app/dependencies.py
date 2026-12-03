"""
Shared dependencies for the routes.

FastAPI calls these for us (dependency injection). In tests we swap them
for fakes with app.dependency_overrides, so no real Gemini/Qdrant/Redis is needed.

@lru_cache on a function with no arguments = "create it once, then reuse it".
Clients like Qdrant keep a connection pool, so one shared client is right.
"""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from google import genai
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.integrations.embeddings import Embedder, GeminiEmbedder
from app.integrations.vector_store import QdrantVectorStore, VectorStore
from app.services.ingestion_service import IngestionService

# Write "db: DbSession" in a route instead of "db: Session = Depends(get_db)"
DbSession = Annotated[Session, Depends(get_db)]


# ---------- external clients (one each for the whole app) ----------


@lru_cache
def get_genai_client() -> genai.Client:
    return genai.Client(api_key=settings.gemini_api_key)


@lru_cache
def get_embedder() -> Embedder:
    return GeminiEmbedder(get_genai_client(), settings.embedding_model, settings.embedding_dimensions)


@lru_cache
def get_vector_store() -> VectorStore:
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=10)
    return QdrantVectorStore(client, settings.qdrant_collection, settings.embedding_dimensions)


# ---------- services (a new one per request, with that request's db session) ----------


def get_ingestion_service(
    db: DbSession,
    embedder: Annotated[Embedder, Depends(get_embedder)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
) -> IngestionService:
    return IngestionService(db, embedder, vector_store, settings.max_upload_bytes)


IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
