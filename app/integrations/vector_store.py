"""
Vector store: saves chunk vectors in Qdrant and finds the chunks closest to a question.

Each Qdrant "point" = one chunk: its vector + a payload with the chunk text and
which document it came from. Search compares the question's vector with every
chunk vector (cosine similarity) and returns the best matches.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.core.exceptions import ExternalServiceError

# Errors meaning "Qdrant is down or refused the request"
QDRANT_ERRORS = (UnexpectedResponse, ResponseHandlingException)


@dataclass(frozen=True)
class ChunkRecord:
    """A chunk ready to be saved."""

    document_id: uuid.UUID
    filename: str
    chunk_index: int
    text: str
    vector: list[float]


@dataclass(frozen=True)
class SearchHit:
    """A chunk found by a search, with how similar it is (higher = closer)."""

    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class VectorStore(Protocol):
    def add_chunks(self, chunks: Sequence[ChunkRecord]) -> None: ...

    def search(self, vector: list[float], limit: int) -> list[SearchHit]: ...

    def delete_document(self, document_id: uuid.UUID) -> None: ...

    def is_healthy(self) -> bool: ...


class QdrantVectorStore:
    UPSERT_BATCH_SIZE = 256

    def __init__(self, client: QdrantClient, collection: str, dimensions: int) -> None:
        self._client = client
        self._collection = collection
        self._dimensions = dimensions
        self._collection_ready = False

    def _ensure_collection(self) -> None:
        """Create the collection the first time we need it (not at import time,
        so the API still starts even if Qdrant is a few seconds slower)."""
        if self._collection_ready:
            return
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=models.VectorParams(size=self._dimensions, distance=models.Distance.COSINE),
            )
            # An index on document_id makes "delete all chunks of document X" fast
            self._client.create_payload_index(
                collection_name=self._collection,
                field_name="document_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        self._collection_ready = True

    def add_chunks(self, chunks: Sequence[ChunkRecord]) -> None:
        points = [
            models.PointStruct(
                # Same document + same position -> same id, so re-saving a chunk
                # overwrites it instead of creating a duplicate
                id=str(uuid.uuid5(chunk.document_id, str(chunk.chunk_index))),
                vector=chunk.vector,
                payload={
                    "document_id": str(chunk.document_id),
                    "filename": chunk.filename,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                },
            )
            for chunk in chunks
        ]
        try:
            self._ensure_collection()
            for start in range(0, len(points), self.UPSERT_BATCH_SIZE):
                self._client.upsert(self._collection, points=points[start : start + self.UPSERT_BATCH_SIZE])
        except QDRANT_ERRORS as exc:
            raise ExternalServiceError("Vector database is unavailable") from exc

    def search(self, vector: list[float], limit: int) -> list[SearchHit]:
        try:
            self._ensure_collection()
            response = self._client.query_points(self._collection, query=vector, limit=limit, with_payload=True)
        except QDRANT_ERRORS as exc:
            raise ExternalServiceError("Vector database is unavailable") from exc

        hits: list[SearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                SearchHit(
                    document_id=str(payload.get("document_id", "")),
                    filename=str(payload.get("filename", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=str(payload.get("text", "")),
                    score=point.score,
                )
            )
        return hits

    def delete_document(self, document_id: uuid.UUID) -> None:
        only_this_document = models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=str(document_id)))]
        )
        try:
            self._ensure_collection()
            self._client.delete(self._collection, points_selector=models.FilterSelector(filter=only_this_document))
        except QDRANT_ERRORS as exc:
            raise ExternalServiceError("Vector database is unavailable") from exc

    def is_healthy(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False
