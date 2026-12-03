"""
Database setup: engine, session and the Base class for models.
"""

from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

# The engine manages the connections to PostgreSQL.
# pool_pre_ping checks a connection is still alive before using it.
engine = create_engine(settings.database_url, pool_pre_ping=True)

# SessionLocal() gives us a new session (a "conversation" with the database)
SessionLocal = sessionmaker(bind=engine, autoflush=False)


class Base(DeclarativeBase):
    """All our models (Document, Booking) inherit from this."""


def get_db() -> Iterator[Session]:
    """
    Gives one database session per request and always closes it at the end.
    Used in routes through the DbSession type in app/dependencies.py.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
