"""
Document table: one row per uploaded file.

The text chunks and their vectors live in Qdrant. This table keeps the
metadata about each upload (name, size, how it was chunked, when).
"""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Enum, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base
from app.models.enums import ChunkingStrategy


class Document(Base):
    __tablename__ = "documents"

    # UUID instead of 1, 2, 3... The same id is stored on every chunk in Qdrant,
    # so we can find or delete all chunks of one document.
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(100))
    size_bytes: Mapped[int] = mapped_column(Integer)

    # Saved as plain text ("fixed" / "sentence") so a new strategy
    # doesn't need a database enum change
    chunking_strategy: Mapped[ChunkingStrategy] = mapped_column(
        Enum(ChunkingStrategy, native_enum=False, length=20, values_callable=lambda e: [m.value for m in e])
    )
    chunk_size: Mapped[int] = mapped_column(Integer)
    chunk_overlap: Mapped[int] = mapped_column(Integer)
    chunk_count: Mapped[int] = mapped_column(Integer)
    character_count: Mapped[int] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
