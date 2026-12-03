"""
Tests for interview booking through the chat.

The fake LLM plays the part of Gemini: in a real chat, Gemini decides when to
call book_interview. Here we queue that tool call ourselves and check that our
code validates, saves and confirms it correctly.
"""

from typing import Any

from fastapi.testclient import TestClient

from app.integrations.llm import ToolCall
from tests.fakes import FakeChatModel

GOOD_DETAILS = {"name": "Riyaz Katwal", "email": "Riyaz@Example.com", "date": "2030-01-15", "time": "14:30"}


def book(chat_model: FakeChatModel, arguments: dict[str, Any]) -> None:
    chat_model.queue(tool_calls=[ToolCall(name="book_interview", arguments=arguments)])


def test_tool_is_offered_and_date_is_in_prompt(client: TestClient, chat_model: FakeChatModel) -> None:
    client.post("/chat", json={"message": "I want to book an interview"})
    call = chat_model.calls[-1]
    assert [tool.name for tool in call["tools"]] == ["book_interview"]
    assert "Current date and time:" in call["system_prompt"]


def test_multi_turn_booking_is_saved(client: TestClient, chat_model: FakeChatModel) -> None:
    # Turn 1: the LLM asks for the missing details
    chat_model.queue("Sure! What is your full name, email, and preferred date and time?")
    session_id = client.post("/chat", json={"message": "I'd like to book an interview"}).json()["session_id"]

    # Turn 2: the user answers, the LLM repeats the details and asks to confirm
    chat_model.queue("rewritten query")
    chat_model.queue("Riyaz Katwal, riyaz@example.com, 2030-01-15 at 14:30. Shall I book it?")
    client.post(
        "/chat",
        json={"session_id": session_id, "message": "Riyaz Katwal, Riyaz@Example.com, 15 Jan 2030 at 2:30pm"},
    )

    # Turn 3: the user confirms, the LLM calls the tool
    chat_model.queue("rewritten query")
    book(chat_model, GOOD_DETAILS)
    body = client.post("/chat", json={"session_id": session_id, "message": "Yes, book it"}).json()

    assert body["booking"]["name"] == "Riyaz Katwal"
    assert body["booking"]["email"] == "riyaz@example.com"  # saved in lower case
    assert body["booking"]["interview_date"] == "2030-01-15"
    assert body["booking"]["interview_time"] == "14:30:00"
    assert body["booking"]["session_id"] == session_id
    assert "Your interview is booked, Riyaz Katwal" in body["answer"]
    assert "Tuesday, 15 January 2030" in body["answer"]

    # The LLM saw all earlier turns when it decided to book
    assert len(chat_model.calls[-1]["messages"]) == 5

    # Stored in the database and readable through the bookings API
    bookings = client.get("/bookings").json()
    assert len(bookings) == 1
    assert client.get(f"/bookings/{bookings[0]['id']}").json()["name"] == "Riyaz Katwal"

    # The confirmation is part of the chat history
    history = client.get(f"/chat/{session_id}/history").json()["messages"]
    assert history[-1]["content"] == body["answer"]


def test_invalid_email_is_not_saved(client: TestClient, chat_model: FakeChatModel) -> None:
    book(chat_model, {**GOOD_DETAILS, "email": "not-an-email"})
    body = client.post("/chat", json={"message": "book it"}).json()

    assert body["booking"] is None
    assert "valid email address" in body["answer"]
    assert client.get("/bookings").json() == []


def test_missing_and_badly_formatted_fields(client: TestClient, chat_model: FakeChatModel) -> None:
    book(chat_model, {"name": "Riyaz", "email": "riyaz@example.com", "date": "next friday", "time": "25:99"})
    body = client.post("/chat", json={"message": "book it"}).json()

    assert body["booking"] is None
    assert "valid date" in body["answer"] and "valid time" in body["answer"]


def test_past_date_is_rejected(client: TestClient, chat_model: FakeChatModel) -> None:
    book(chat_model, {**GOOD_DETAILS, "date": "2020-01-01"})
    body = client.post("/chat", json={"message": "book it"}).json()

    assert body["booking"] is None
    assert "in the past" in body["answer"]


def test_same_slot_cannot_be_booked_twice(client: TestClient, chat_model: FakeChatModel) -> None:
    book(chat_model, GOOD_DETAILS)
    assert client.post("/chat", json={"message": "book it"}).json()["booking"] is not None

    book(chat_model, {**GOOD_DETAILS, "email": "RIYAZ@example.com"})  # same person, different case
    body = client.post("/chat", json={"message": "book it again"}).json()

    assert body["booking"] is None
    assert "already has an interview" in body["answer"]
    assert len(client.get("/bookings").json()) == 1


def test_other_tool_names_are_ignored(client: TestClient, chat_model: FakeChatModel) -> None:
    chat_model.queue("Here is my answer.", tool_calls=[ToolCall(name="delete_everything", arguments={})])
    body = client.post("/chat", json={"message": "hi"}).json()
    assert body["answer"] == "Here is my answer."
    assert body["booking"] is None


def test_unknown_booking_is_404(client: TestClient) -> None:
    assert client.get("/bookings/00000000-0000-0000-0000-000000000000").status_code == 404
