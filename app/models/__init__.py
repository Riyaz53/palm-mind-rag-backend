# Import every model here so Alembic and the tests see all tables
from app.models.booking import Booking
from app.models.document import Document

__all__ = ["Booking", "Document"]
