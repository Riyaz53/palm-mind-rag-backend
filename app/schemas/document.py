"""
What the documents API sends back.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.enums import ChunkingStrategy


class DocumentRead(BaseModel):
    # from_attributes lets Pydantic read straight from a SQLAlchemy Document
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    content_type: str
    size_bytes: int
    chunking_strategy: ChunkingStrategy
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    character_count: int
    created_at: datetime
