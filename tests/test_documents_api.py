"""
Tests for the Document Ingestion API.
"""

from fastapi.testclient import TestClient

from app.integrations.vector_store import QdrantVectorStore
from tests.fakes import FakeEmbedder
from tests.pdf_helper import make_pdf

SAMPLE_TEXT = (
    "Palm Mind builds AI products. The office is in Kathmandu. "
    "Employees get 18 days of paid leave every year. "
    "The interview process has three rounds: a task, a technical call and a culture call. "
) * 10


def upload(client: TestClient, filename: str, data: bytes, **form: str | int) -> dict[str, object]:
    response = client.post(
        "/documents",
        files={"file": (filename, data, "application/octet-stream")},
        data={key: str(value) for key, value in form.items()},
    )
    assert response.status_code == 201, response.text
    body: dict[str, object] = response.json()
    return body


def test_upload_txt_with_fixed_strategy(client: TestClient, vector_store: QdrantVectorStore) -> None:
    body = upload(client, "handbook.txt", SAMPLE_TEXT.encode(), chunk_size=300, chunk_overlap=50)

    assert body["filename"] == "handbook.txt"
    assert body["chunking_strategy"] == "fixed"
    assert body["chunk_size"] == 300
    assert isinstance(body["chunk_count"], int) and body["chunk_count"] > 1

    # The chunks really are searchable in Qdrant
    hits = vector_store.search(FakeEmbedder().embed_query("paid leave days"), limit=1)
    assert "leave" in hits[0].text
    assert hits[0].document_id == body["id"]


def test_upload_pdf_with_sentence_strategy(client: TestClient) -> None:
    pdf = make_pdf(["Leave policy. Employees get 18 days.", "Interviews have three rounds."])
    body = upload(client, "policy.pdf", pdf, chunking_strategy="sentence", chunk_size=100, chunk_overlap=0)

    assert body["chunking_strategy"] == "sentence"
    assert body["chunk_count"] == 1  # short text fits in one chunk
    assert body["character_count"] == len("Leave policy. Employees get 18 days.\n\nInterviews have three rounds.")


def test_strategies_give_different_chunks(client: TestClient, vector_store: QdrantVectorStore) -> None:
    fixed = upload(client, "a.txt", SAMPLE_TEXT.encode(), chunking_strategy="fixed", chunk_size=200, chunk_overlap=0)
    sentence = upload(
        client, "b.txt", SAMPLE_TEXT.encode(), chunking_strategy="sentence", chunk_size=200, chunk_overlap=0
    )
    all_chunks = vector_store.search(FakeEmbedder().embed_query("Palm Mind"), limit=100)
    fixed_chunks = [hit.text for hit in all_chunks if hit.document_id == fixed["id"]]
    sentence_chunks = [hit.text for hit in all_chunks if hit.document_id == sentence["id"]]

    # Sentence chunks always end at the end of a sentence; fixed ones often don't
    assert all(chunk.endswith(".") for chunk in sentence_chunks)
    assert not all(chunk.endswith(".") for chunk in fixed_chunks)


def test_metadata_is_listed_and_fetched(client: TestClient) -> None:
    created = upload(client, "one.txt", b"Hello there.")

    listed = client.get("/documents").json()
    assert [d["id"] for d in listed] == [created["id"]]

    fetched = client.get(f"/documents/{created['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["filename"] == "one.txt"


def test_delete_removes_metadata_and_vectors(client: TestClient, vector_store: QdrantVectorStore) -> None:
    created = upload(client, "gone.txt", b"Temporary document about penguins.")

    assert client.delete(f"/documents/{created['id']}").status_code == 204
    assert client.get(f"/documents/{created['id']}").status_code == 404
    hits = vector_store.search(FakeEmbedder().embed_query("penguins"), limit=5)
    assert all(hit.document_id != created["id"] for hit in hits)


def test_unknown_document_is_404(client: TestClient) -> None:
    response = client.get("/documents/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}


def test_rejects_other_file_types(client: TestClient) -> None:
    response = client.post("/documents", files={"file": ("image.png", b"\x89PNG", "image/png")})
    assert response.status_code == 415


def test_rejects_empty_file(client: TestClient) -> None:
    response = client.post("/documents", files={"file": ("empty.txt", b"", "text/plain")})
    assert response.status_code == 400


def test_rejects_file_with_no_text(client: TestClient) -> None:
    response = client.post("/documents", files={"file": ("blank.txt", b"   \n\n  ", "text/plain")})
    assert response.status_code == 400
    assert "No text" in response.json()["detail"]


def test_rejects_unknown_strategy(client: TestClient) -> None:
    response = client.post(
        "/documents", files={"file": ("a.txt", b"hi", "text/plain")}, data={"chunking_strategy": "magic"}
    )
    assert response.status_code == 422


def test_rejects_overlap_bigger_than_size(client: TestClient) -> None:
    response = client.post(
        "/documents",
        files={"file": ("a.txt", b"hi", "text/plain")},
        data={"chunk_size": "200", "chunk_overlap": "300"},
    )
    assert response.status_code == 400


def test_rejects_too_large_file(client: TestClient, monkeypatch: object) -> None:
    from app.core.config import settings

    big = b"a" * (settings.max_upload_bytes + 1)
    response = client.post("/documents", files={"file": ("big.txt", big, "text/plain")})
    assert response.status_code == 413


def test_embedding_failure_saves_nothing(client: TestClient, embedder: FakeEmbedder) -> None:
    from app.core.exceptions import ExternalServiceError

    def broken(texts: object) -> list[list[float]]:
        raise ExternalServiceError("Embedding service error: quota exceeded")

    embedder.embed_documents = broken  # type: ignore[method-assign]
    response = client.post("/documents", files={"file": ("a.txt", b"Some text.", "text/plain")})

    assert response.status_code == 503
    assert client.get("/documents").json() == []
