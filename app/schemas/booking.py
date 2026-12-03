"""
Booking data: what we accept from the LLM's tool call and what the API returns.
"""

import uuid
from datetime import date, datetime, time

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class BookingCreate(BaseModel):
    """
    The arguments of the LLM's book_interview tool call.
    We never trust the LLM blindly: Pydantic checks every field here.
    """

    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    date: date  # "2026-12-10"
    time: time  # "14:30"

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        return " ".join(value.split())  # "  Riyaz   Katwal " -> "Riyaz Katwal"


class BookingRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    email: str
    interview_date: date
    interview_time: time
    session_id: str
    created_at: datetime
