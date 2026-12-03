"""
Embeddings: turn text into a list of numbers (a vector) that captures its meaning.
Texts with similar meaning get vectors that point in a similar direction.

The rest of the app only knows the `Embedder` interface. GeminiEmbedder is the
real one; tests use a fake. Switching to OpenAI later would mean writing one
new class here and nothing else.
"""

from collections.abc import Sequence
from typing import Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.exceptions import ExternalServiceError


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per chunk of a document (used while ingesting)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """One vector for a user's question (used while searching)."""
        ...


class GeminiEmbedder:
    # Gemini accepts at most 100 texts in one request
    BATCH_SIZE = 100

    def __init__(self, client: genai.Client, model: str, dimensions: int) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        # Gemini makes slightly different vectors for "a document" and "a question",
        # tuned so questions match the documents that answer them.
        return self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], task_type="RETRIEVAL_QUERY")[0]

    def _embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH_SIZE):
            batch = list(texts[start : start + self.BATCH_SIZE])
            try:
                response = self._client.models.embed_content(
                    model=self._model,
                    contents=batch,  # a list of texts gives one vector per text
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self._dimensions),
                )
            except genai_errors.APIError as exc:
                raise ExternalServiceError(f"Embedding service error: {exc.message or exc}") from exc

            embeddings = response.embeddings or []
            if len(embeddings) != len(batch):
                raise ExternalServiceError("Embedding service returned the wrong number of vectors")
            vectors.extend(list(embedding.values or []) for embedding in embeddings)
        return vectors
