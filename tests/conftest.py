"""
Test setup shared by every test file.

The environment variables are set BEFORE the app is imported, so the
settings never point at the real database or use a real API key.
"""

import os

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["GEMINI_API_KEY"] = "test-key"
os.environ["REDIS_URL"] = "redis://localhost:6379/15"
os.environ["LOG_LEVEL"] = "WARNING"

from collections.abc import Iterator  # noqa: E402

import fakeredis  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.core.database import Base, get_db  # noqa: E402
from app.dependencies import get_chat_memory, get_chat_model, get_embedder, get_vector_store  # noqa: E402
from app.integrations.chat_memory import RedisChatMemory  # noqa: E402
from app.integrations.vector_store import QdrantVectorStore  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Booking, Document  # noqa: E402,F401  (registers the tables)
from tests.fakes import DIMENSIONS, FakeChatModel, FakeEmbedder  # noqa: E402


@pytest.fixture
def db_session() -> Iterator[Session]:
    # A fresh in-memory SQLite database per test. StaticPool = one shared
    # connection, so every thread of the test client sees the same database.
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def vector_store() -> QdrantVectorStore:
    # Qdrant has a real in-memory mode: same code, real vector search, no server
    return QdrantVectorStore(QdrantClient(location=":memory:"), "test_documents", DIMENSIONS)


@pytest.fixture
def chat_model() -> FakeChatModel:
    return FakeChatModel()


@pytest.fixture
def memory() -> RedisChatMemory:
    # fakeredis behaves like a real Redis server, but lives in memory
    return RedisChatMemory(fakeredis.FakeRedis(decode_responses=True), max_messages=20, ttl_seconds=3600)


@pytest.fixture
def client(
    db_session: Session,
    embedder: FakeEmbedder,
    vector_store: QdrantVectorStore,
    chat_model: FakeChatModel,
    memory: RedisChatMemory,
) -> Iterator[TestClient]:
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_chat_model] = lambda: chat_model
    app.dependency_overrides[get_chat_memory] = lambda: memory
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
