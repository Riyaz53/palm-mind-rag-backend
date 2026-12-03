"""
Document ingestion: file -> text -> chunks -> vectors -> Qdrant, metadata -> PostgreSQL.
"""

import logging
import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import BadRequestError, NotFoundError, PayloadTooLargeError
from app.integrations.embeddings import Embedder
from app.integrations.vector_store import ChunkRecord, VectorStore
from app.models.document import Document
from app.models.enums import ChunkingStrategy
from app.services.chunking import chunk_text
from app.services.text_extraction import extract_text, get_extension

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(self, db: Session, embedder: Embedder, vector_store: VectorStore, max_upload_bytes: int) -> None:
        self._db = db
        self._embedder = embedder
        self._vector_store = vector_store
        self._max_upload_bytes = max_upload_bytes

    def ingest(
        self,
        *,
        filename: str,
        content_type: str,
        data: bytes,
        strategy: ChunkingStrategy,
        chunk_size: int,
        chunk_overlap: int,
    ) -> Document:
        # 1. Check the file before doing any expensive work
        get_extension(filename)  # raises 415 for anything but .pdf / .txt
        if not data:
            raise BadRequestError("The file is empty")
        if len(data) > self._max_upload_bytes:
            raise PayloadTooLargeError(f"File is larger than {self._max_upload_bytes // (1024 * 1024)} MB")
        if chunk_overlap >= chunk_size:
            raise BadRequestError("chunk_overlap must be smaller than chunk_size")

        # 2. File -> text -> chunks
        text = extract_text(filename, data)
        if not text:
            raise BadRequestError("No text found in the file (scanned/image-only PDFs are not supported)")
        chunks = chunk_text(text, strategy, chunk_size, chunk_overlap)

        # 3. Chunks -> vectors (one call per 100 chunks to Gemini)
        vectors = self._embedder.embed_documents(chunks)

        # 4. Save. Vectors go to Qdrant first, then the metadata row is committed.
        #    If the database step fails we remove the vectors again, so we never
        #    keep chunks that belong to a document nobody knows about.
        document = Document(
            id=uuid.uuid4(),
            filename=filename,
            content_type=content_type,
            size_bytes=len(data),
            chunking_strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_count=len(chunks),
            character_count=len(text),
        )
        records = [
            ChunkRecord(document_id=document.id, filename=filename, chunk_index=i, text=chunk, vector=vector)
            for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        self._vector_store.add_chunks(records)

        try:
            self._db.add(document)
            self._db.commit()
        except Exception:
            self._db.rollback()
            logger.exception("Saving document metadata failed, removing its vectors")
            self._vector_store.delete_document(document.id)
            raise

        self._db.refresh(document)
        logger.info("Ingested %s: %d chunks (%s)", filename, len(chunks), strategy.value)
        return document

    def list_documents(self) -> Sequence[Document]:
        return self._db.scalars(select(Document).order_by(Document.created_at.desc())).all()

    def get_document(self, document_id: uuid.UUID) -> Document:
        document = self._db.get(Document, document_id)
        if document is None:
            raise NotFoundError("Document not found")
        return document

    def delete_document(self, document_id: uuid.UUID) -> None:
        document = self.get_document(document_id)
        # Vectors first: if Qdrant is down we stop here and the row stays,
        # so the user can simply try again.
        self._vector_store.delete_document(document.id)
        self._db.delete(document)
        self._db.commit()
