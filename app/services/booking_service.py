"""
Interview bookings.

The LLM collects the details in the chat and asks us to call book_interview.
This file decides whether those details are acceptable and saves them.
The LLM never writes to the database itself.
"""

import logging
import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.integrations.llm import ToolDefinition
from app.models.booking import Booking
from app.schemas.booking import BookingCreate

logger = logging.getLogger(__name__)

# What the LLM is told about the tool. The JSON Schema says which arguments it
# must send and in which format.
BOOK_INTERVIEW_TOOL = ToolDefinition(
    name="book_interview",
    description=(
        "Book a job interview. Call this only when you know the user's full name, email, "
        "date and time, and the user has confirmed these details are correct."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Full name of the candidate"},
            "email": {"type": "string", "description": "Email address of the candidate"},
            "date": {"type": "string", "description": "Interview date as YYYY-MM-DD"},
            "time": {"type": "string", "description": "Interview time in 24-hour format, HH:MM"},
        },
        "required": ["name", "email", "date", "time"],
    },
)

# Friendly words for each field, used in error messages to the user
_FIELD_HINTS = {
    "name": "your full name",
    "email": "a valid email address",
    "date": "a valid date (for example 2026-12-10)",
    "time": "a valid time (for example 14:30)",
}


class BookingRejected(Exception):
    """The details can't be booked. The message is safe to show to the user."""


class BookingService:
    def __init__(self, db: Session, tz: ZoneInfo) -> None:
        self._db = db
        self._tz = tz

    def book_from_tool_call(self, arguments: dict[str, Any], session_id: str) -> Booking:
        # 1. Check the types/formats of what the LLM sent
        try:
            details = BookingCreate.model_validate(arguments)
        except ValidationError as exc:
            bad_fields = sorted({str(error["loc"][0]) for error in exc.errors() if error["loc"]})
            hints = [_FIELD_HINTS.get(field, field) for field in bad_fields] or ["the booking details"]
            raise BookingRejected("I still need " + " and ".join(hints) + ".") from exc

        # 2. Business rule: only future times. The user means local time.
        starts_at = datetime.combine(details.date, details.time, tzinfo=self._tz)
        if starts_at <= datetime.now(self._tz):
            raise BookingRejected("That date and time is in the past. Please choose a future time.")

        # 3. Don't save the same booking twice
        if self._find_existing(details) is not None:
            raise BookingRejected(
                f"{details.email} already has an interview booked on {details.date} at {details.time:%H:%M}."
            )

        booking = Booking(
            id=uuid.uuid4(),
            name=details.name,
            email=str(details.email).lower(),
            interview_date=details.date,
            interview_time=details.time.replace(second=0, microsecond=0),
            session_id=session_id,
        )
        try:
            self._db.add(booking)
            self._db.commit()
        except IntegrityError as exc:
            # Two identical requests at the same moment: both passed step 3,
            # the database's unique constraint stops the second one.
            self._db.rollback()
            raise BookingRejected("That interview slot is already booked for this email.") from exc

        self._db.refresh(booking)
        logger.info("Booked interview %s for session %s", booking.id, session_id)
        return booking

    def _find_existing(self, details: BookingCreate) -> Booking | None:
        return self._db.scalars(
            select(Booking).where(
                Booking.email == str(details.email).lower(),
                Booking.interview_date == details.date,
                Booking.interview_time == details.time.replace(second=0, microsecond=0),
            )
        ).first()

    def list_bookings(self) -> Sequence[Booking]:
        return self._db.scalars(
            select(Booking).order_by(Booking.interview_date, Booking.interview_time)
        ).all()

    def get_booking(self, booking_id: uuid.UUID) -> Booking:
        booking = self._db.get(Booking, booking_id)
        if booking is None:
            raise NotFoundError("Booking not found")
        return booking
