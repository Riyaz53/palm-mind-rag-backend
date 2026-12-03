"""
Tests for the conversational RAG API (retrieval, memory, multi-turn).
"""

from fastapi.testclient import TestClient

from app.integrations.chat_memory import RedisChatMemory
from app.services.prompts import REWRITE_SYSTEM_PROMPT
from tests.fakes import FakeChatModel

HANDBOOK = (
    "Leave policy. Employees get 18 days of paid leave every year. "
    "Unused leave can be carried over to the next year, up to 5 days.\n\n"
    "Office. The office is in Kathmandu and opens at 9 AM.\n\n"
    "Interviews. The interview process has three rounds: a task, a technical call and a culture call."
)


def upload_handbook(client: TestClient) -> None:
    response = client.post(
        "/documents",
        files={"file": ("handbook.txt", HANDBOOK.encode(), "text/plain")},
        data={"chunking_strategy": "sentence", "chunk_size": "150", "chunk_overlap": "0"},
    )
    assert response.status_code == 201


def test_answer_uses_retrieved_chunks(client: TestClient, chat_model: FakeChatModel) -> None:
    upload_handbook(client)
    chat_model.queue("Employees get 18 days of paid leave.")

    response = client.post("/chat", json={"message": "How many days of paid leave do employees get?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Employees get 18 days of paid leave."
    assert body["session_id"]
    # The best source is the leave chunk, and it was given to the LLM as context
    assert "18 days" in body["sources"][0]["text"]
    assert body["sources"][0]["filename"] == "handbook.txt"
    assert "18 days of paid leave" in chat_model.calls[-1]["system_prompt"]


def test_first_message_is_not_rewritten(client: TestClient, chat_model: FakeChatModel) -> None:
    client.post("/chat", json={"message": "Hello"})
    # Only one LLM call: the answer. No rewrite step without history.
    assert len(chat_model.calls) == 1
    assert chat_model.calls[0]["system_prompt"] != REWRITE_SYSTEM_PROMPT


def test_history_is_saved_in_redis(client: TestClient, memory: RedisChatMemory) -> None:
    session_id = client.post("/chat", json={"message": "Hi"}).json()["session_id"]

    history = client.get(f"/chat/{session_id}/history").json()["messages"]
    assert history == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "fake answer"},
    ]
    assert len(memory.get_history(session_id)) == 2


def test_follow_up_is_rewritten_and_history_sent(client: TestClient, chat_model: FakeChatModel) -> None:
    upload_handbook(client)

    chat_model.queue("There are three rounds.")
    session_id = client.post("/chat", json={"message": "Tell me about the interview process"}).json()["session_id"]

    # Second turn: "what are they?" only makes sense with the history.
    chat_model.queue("interview process rounds")  # the rewrite step's reply
    chat_model.queue("A task, a technical call and a culture call.")
    body = client.post("/chat", json={"message": "What are they?", "session_id": session_id}).json()

    rewrite_call, answer_call = chat_model.calls[-2], chat_model.calls[-1]
    # 1. The rewrite step saw the earlier conversation
    assert rewrite_call["system_prompt"] == REWRITE_SYSTEM_PROMPT
    assert "Tell me about the interview process" in rewrite_call["messages"][0].content
    # 2. The search used the rewritten query, so it found the interview chunk
    assert "three rounds" in body["sources"][0]["text"]
    # 3. The answer step got the full conversation, not just the last message
    assert [m.content for m in answer_call["messages"]] == [
        "Tell me about the interview process",
        "There are three rounds.",
        "What are they?",
    ]


def test_sessions_are_separate(client: TestClient) -> None:
    first = client.post("/chat", json={"message": "I am session one"}).json()["session_id"]
    second = client.post("/chat", json={"message": "I am session two"}).json()["session_id"]

    assert first != second
    assert client.get(f"/chat/{first}/history").json()["messages"][0]["content"] == "I am session one"


def test_client_can_choose_session_id(client: TestClient) -> None:
    body = client.post("/chat", json={"message": "Hi", "session_id": "my-session_1"}).json()
    assert body["session_id"] == "my-session_1"


def test_clear_history(client: TestClient) -> None:
    session_id = client.post("/chat", json={"message": "Hi"}).json()["session_id"]
    assert client.delete(f"/chat/{session_id}").status_code == 204
    assert client.get(f"/chat/{session_id}/history").json()["messages"] == []


def test_memory_keeps_only_latest_messages(memory: RedisChatMemory) -> None:
    from app.schemas.chat import ChatMessage, ChatRole

    for i in range(30):
        memory.add_messages("s", [ChatMessage(role=ChatRole.USER, content=str(i))])
    history = memory.get_history("s")
    assert len(history) == 20
    assert history[-1].content == "29"


def test_no_documents_still_answers(client: TestClient, chat_model: FakeChatModel) -> None:
    body = client.post("/chat", json={"message": "What is the leave policy?"}).json()
    assert body["sources"] == []
    assert "(no relevant documents found)" in chat_model.calls[0]["system_prompt"]


def test_empty_llm_reply_gets_fallback(client: TestClient, chat_model: FakeChatModel) -> None:
    chat_model.queue("")
    body = client.post("/chat", json={"message": "Hi"}).json()
    assert "rephrase" in body["answer"]


def test_invalid_requests(client: TestClient) -> None:
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "session_id": "bad id!"}).status_code == 422
    assert client.post("/chat", json={"message": "x" * 2001}).status_code == 422
