"""
Shared dependencies for the routes.

FastAPI calls these for us (dependency injection). In tests we swap them
for fakes with app.dependency_overrides, so no real Gemini/Qdrant/Redis is needed.
"""

from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from app.core.database import get_db

# Write "db: DbSession" in a route instead of "db: Session = Depends(get_db)"
DbSession = Annotated[Session, Depends(get_db)]
