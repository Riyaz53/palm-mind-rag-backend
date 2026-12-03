"""
Entry point of the backend.

Run locally with:  uvicorn app.main:app --reload
API docs (Swagger) are then at http://localhost:8000/docs
"""

import logging

from fastapi import FastAPI

from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging_config import setup_logging
from app.routers import bookings, chat, documents, health

# Set up logging first so everything after this can log
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Document RAG API",
    description=(
        "Upload PDF/TXT documents, then chat with them. "
        "The assistant can also book an interview for you."
    ),
    version="1.0.0",
)

# Turn our custom errors (NotFoundError, ...) into JSON responses
register_exception_handlers(app)

# Add the endpoints from each router
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(bookings.router)
