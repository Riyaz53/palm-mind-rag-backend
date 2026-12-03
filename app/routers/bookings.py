"""
Read the interview bookings made through the chat.
(Bookings are created only by the chat, through the LLM's tool call.)
"""

import uuid

from fastapi import APIRouter

from app.dependencies import BookingServiceDep
from app.schemas.booking import BookingRead

router = APIRouter(prefix="/bookings", tags=["Bookings"])


@router.get("", response_model=list[BookingRead])
def list_bookings(service: BookingServiceDep) -> list[BookingRead]:
    """All bookings, soonest first."""
    return [BookingRead.model_validate(b) for b in service.list_bookings()]


@router.get("/{booking_id}", response_model=BookingRead)
def get_booking(booking_id: uuid.UUID, service: BookingServiceDep) -> BookingRead:
    return BookingRead.model_validate(service.get_booking(booking_id))
