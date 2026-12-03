"""
Booking table: interviews booked through the chat.
"""

import uuid
from datetime import date, datetime, time

from sqlalchemy import Date, DateTime, String, Time, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class Booking(Base):
    __tablename__ = "bookings"
    # The same person can't book the same slot twice (e.g. if the chat
    # repeats the booking). The database enforces it, not only our code.
    __table_args__ = (
        UniqueConstraint("email", "interview_date", "interview_time", name="uq_booking_email_slot"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100))
    email: Mapped[str] = mapped_column(String(255), index=True)
    interview_date: Mapped[date] = mapped_column(Date)
    interview_time: Mapped[time] = mapped_column(Time)
    # Which chat session made the booking (useful for support / debugging)
    session_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
