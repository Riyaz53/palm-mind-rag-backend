"""
Document Ingestion API.

Routes stay thin: read the request, call the service, return the result.
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile, status

from app.core.config import settings
from app.dependencies import IngestionServiceDep
from app.models.enums import ChunkingStrategy
from app.schemas.document import DocumentRead

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("", response_model=DocumentRead, status_code=status.HTTP_201_CREATED)
def upload_document(
    service: IngestionServiceDep,
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    chunking_strategy: Annotated[
        ChunkingStrategy,
        Form(description="fixed = cut every N characters; sentence = group whole sentences"),
    ] = ChunkingStrategy.FIXED,
    chunk_size: Annotated[int, Form(ge=100, le=8000, description="Target chunk size in characters")] = (
        settings.default_chunk_size
    ),
    chunk_overlap: Annotated[int, Form(ge=0, le=4000, description="Characters shared by neighbouring chunks")] = (
        settings.default_chunk_overlap
    ),
) -> DocumentRead:
    """Upload a file, split it into chunks, embed them and store them for search."""
    # Read at most one byte more than the limit: enough to know it's too big
    # without loading a huge file into memory.
    data = file.file.read(settings.max_upload_bytes + 1)
    document = service.ingest(
        filename=file.filename or "upload",
        content_type=file.content_type or "application/octet-stream",
        data=data,
        strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return DocumentRead.model_validate(document)


@router.get("", response_model=list[DocumentRead])
def list_documents(service: IngestionServiceDep) -> list[DocumentRead]:
    """All uploaded documents, newest first."""
    return [DocumentRead.model_validate(d) for d in service.list_documents()]


@router.get("/{document_id}", response_model=DocumentRead)
def get_document(document_id: uuid.UUID, service: IngestionServiceDep) -> DocumentRead:
    return DocumentRead.model_validate(service.get_document(document_id))


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: uuid.UUID, service: IngestionServiceDep) -> None:
    """Delete the document and all of its chunks from the vector database."""
    service.delete_document(document_id)
